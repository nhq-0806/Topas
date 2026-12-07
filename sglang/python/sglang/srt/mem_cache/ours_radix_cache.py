"""
OursRadixCache: 支持动态 agent 前缀 GPU ↔ CPU swap 的 Radix Cache

核心语义：
    - 维护 active agent 集合 _active_agents
    - x_a=1 (agent 在 active 集合中) 时，该 agent 的 system prompt KV
      驻留在 GPU，受 hard residency 保护，不参与普通 LRU eviction
    - x_a=0 时，该 agent 的 system prompt KV 被 swap-out 到 CPU 内存，
      GPU 侧的 KV slot 被释放，供其他请求使用
    - 重新 x_a=1 时，从 CPU swap-in 回 GPU，恢复到 radix tree 中，
      代价远小于重新 prefill

    swap 路径利用 SGLang 已有的 get_cpu_copy / load_cpu_copy 接口，
    对 token_to_kv_pool 做 GPU ↔ CPU 数据搬运。

    不依赖 radix_cache_pin.py，直接继承 RadixCache。
"""

from __future__ import annotations

import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch

from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode

logger = logging.getLogger(__name__)


@dataclass
class _SwappedAgentEntry:
    """一个被 swap-out 到 CPU 的 agent system prompt 的完整快照"""
    agent_id: str
    node_snapshots: List[Tuple[RadixKey, object, int]] = field(default_factory=list)
    swap_out_time: float = 0.0


class OursRadixCache(RadixCache):
    """带动态 agent 前缀 GPU ↔ CPU swap 的 Radix Cache"""

    def __init__(self, *args, **kwargs):
        self._active_agents: Set[str] = set()
        self._protected_node_ids: Set[int] = set()
        self._protected_evictable_tokens: int = 0
        self._cpu_swap_cache: Dict[str, _SwappedAgentEntry] = {}
        self._swap_out_count: int = 0
        self._swap_in_count: int = 0
        self._swap_out_tokens: int = 0
        self._swap_in_tokens: int = 0
        self._swap_out_events_per_agent: Dict[str, int] = {}
        self._swap_out_tokens_per_agent: Dict[str, int] = {}
        self._swap_in_events_per_agent: Dict[str, int] = {}
        self._swap_in_tokens_per_agent: Dict[str, int] = {}
        self._ours_emergency_events: int = 0
        self._ours_emergency_freed_tokens: int = 0

        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self._active_agents.clear()
        self._protected_node_ids.clear()
        self._protected_evictable_tokens = 0
        self._cpu_swap_cache.clear()
        self._swap_out_count = 0
        self._swap_in_count = 0
        self._swap_out_tokens = 0
        self._swap_in_tokens = 0
        self._swap_out_events_per_agent.clear()
        self._swap_out_tokens_per_agent.clear()
        self._swap_in_events_per_agent.clear()
        self._swap_in_tokens_per_agent.clear()
        self._ours_emergency_events = 0
        self._ours_emergency_freed_tokens = 0

    # ========================================================================
    # 核心 API：set_active_agents / is_agent_resident
    # ========================================================================

    def set_active_agents(self, agents: Set[str]) -> None:
        """
        每轮调度后由 scheduler 调用（在 retract 之后），更新 active agent 集合。

        语义：
        - 被移除的 agent (x_a: 1→0)：swap-out system prompt KV 到 CPU
        - 新加入的 agent (x_a: 0→1)：swap-in system prompt KV 回 GPU
        """
        old = set(self._active_agents)
        new = set(agents)

        to_deactivate = old - new
        to_activate = new - old
        realized_active = set()

        for aid in to_deactivate:
            self._unprotect_agent(aid)
            if not self._swap_out_agent(aid):
                # A running/cooldown request still owns a lock in this branch.
                # The requested transition did not happen, so retain both the
                # residency protection and the truthful active-set state.
                self._protect_agent(aid)
                realized_active.add(aid)

        for aid in to_activate:
            self._swap_in_agent(aid)
            self._protect_agent(aid)
            if self.is_agent_resident(aid):
                realized_active.add(aid)
            elif aid not in self._cpu_swap_cache:
                # A cold prefix has no bytes to restore yet. Keep it selected
                # so the first admitted request auto-protects the prefix it
                # creates; do not apply the same treatment to a failed swap.
                realized_active.add(aid)

        for aid in (new & old):
            # Keep a failed CPU->GPU transfer retryable while the agent remains
            # selected. A failed swap-in must retain its CPU snapshot.
            if aid in self._cpu_swap_cache:
                self._swap_in_agent(aid)
            self._protect_agent(aid)
            if self.is_agent_resident(aid):
                realized_active.add(aid)
            elif aid not in self._cpu_swap_cache:
                realized_active.add(aid)

        # A failed swap-in retains its CPU snapshot and is retried on the next
        # admission point rather than being reported as resident. Cold selected
        # agents remain pending so their first prefill can establish residency.
        self._active_agents = realized_active
        self._recompute_tree_accounting()

    def is_agent_resident(self, agent_id: str) -> bool:
        """判断 agent 的 system prompt 是否当前完整驻留在 GPU KV cache 中。"""
        s_a = self._agent_sys_prompt_len.get(agent_id, 0)
        if s_a <= 0:
            return False
        nodes = self._agent_sys_prefix_path(agent_id, s_a, split_boundary=False)
        return nodes is not None and sum(len(node.key) for node in nodes) >= s_a

    def get_agent_activation_cost(self, agent_id: str) -> int:
        """Return static KV removed from the dynamic budget on activation.

        A hot-but-evictable prefix is already included in the solver's dynamic
        budget and becomes protected, while a CPU-swapped prefix is newly
        allocated. Both reserve the exact system-prefix length. A cold agent
        remains zero until a request creates its prefix through normal prefill.
        """
        if self.is_agent_resident(agent_id):
            return int(self._agent_sys_prompt_len.get(agent_id, 0))
        entry = self._cpu_swap_cache.get(agent_id)
        if entry is None:
            return 0
        return sum(snapshot[2] for snapshot in entry.node_snapshots)

    def get_agent_activation_request_credit(self, agent_id: str) -> int:
        """Prefix bytes already included in a pre-transition request estimate.

        CPU-swapped prefixes are absent from the current prefix match, so the
        request estimator includes them and needs a credit after static swap-in.
        A hot prefix is already matched and therefore gets no second credit.
        """
        if self.is_agent_resident(agent_id):
            return 0
        entry = self._cpu_swap_cache.get(agent_id)
        if entry is None:
            return 0
        return sum(snapshot[2] for snapshot in entry.node_snapshots)

    def get_agent_release_credit(self, agent_id: str) -> int:
        """Conservative static-prefix credit after a planned swap-out."""
        if not self.is_agent_resident(agent_id):
            return 0
        return int(self._agent_sys_prompt_len.get(agent_id, 0))

    def filter_request_owned_indices(
        self, req, token_indices: torch.Tensor
    ) -> torch.Tensor:
        """Exclude slots still owned by this agent's radix-tree branch.

        ``ScheduleBatch.release_req`` normally owns only the suffix after
        ``req.prefix_indices``. If that boundary is stale, releasing an index
        that is still present in the radix tree would make a later swap-out or
        eviction free the same slot again. Keep those exact tree-owned slots
        cached and release only the remaining request-owned suffix.
        """
        if token_indices.numel() == 0:
            return token_indices

        agent_id = str(getattr(req, "extra_key", "") or "")
        if not agent_id:
            return token_indices

        candidate_slots = [
            int(slot) for slot in token_indices.detach().cpu().reshape(-1).tolist()
        ]
        page_size = max(1, int(self.page_size))
        candidate_units = {slot // page_size for slot in candidate_slots}
        tree_owned_units = set()
        stack = [
            child
            for child in self.root_node.children.values()
            if getattr(child.key, "extra_key", None) == agent_id
        ]
        while stack:
            node = stack.pop()
            if node.value is not None and len(node.value) > 0:
                tree_owned_units.update(
                    int(slot) // page_size
                    for slot in node.value.detach().cpu().reshape(-1).tolist()
                    if int(slot) // page_size in candidate_units
                )
            stack.extend(node.children.values())

        if not tree_owned_units:
            return token_indices

        keep_mask = torch.tensor(
            [
                slot // page_size not in tree_owned_units
                for slot in candidate_slots
            ],
            dtype=torch.bool,
            device=token_indices.device,
        )
        logger.error(
            "[ours_cache] request release overlaps %d radix-owned KV units; "
            "preserving them for cache eviction/swap (agent=%s, rid=%r)",
            len(tree_owned_units),
            agent_id,
            getattr(req, "rid", None),
        )
        return token_indices[keep_mask]

    # ========================================================================
    # Swap-out：GPU → CPU，释放 GPU KV slot
    # ========================================================================

    def _delete_leaf(self, node: TreeNode) -> None:
        """Remove a leaf and keep evictable_size_/protected_size_ in sync."""
        if node == self.root_node or node.parent is None:
            raise RuntimeError("cannot delete the radix root or a detached node")
        for k, v in node.parent.children.items():
            if v == node:
                break
        else:
            raise RuntimeError("attempted to delete a node missing from its parent")
        del node.parent.children[k]
        tok = len(node.key)
        if node.lock_ref < 0:
            raise RuntimeError(
                f"negative radix lock_ref on delete: node_id={node.id}, lock_ref={node.lock_ref}"
            )
        if node.lock_ref > 0:
            self.protected_size_ -= tok
        else:
            self.evictable_size_ -= tok
        self._protected_node_ids.discard(node.id)

    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int):
        """Keep logical system-prefix protection exact across radix splits."""
        child_was_protected = child.id in self._protected_node_ids
        agent_id = getattr(child.key, "extra_key", None) if child.key else None
        new_node = super()._split_node(key, child, split_len)
        if child_was_protected:
            # The old node may have compacted [system prefix | request suffix].
            # Its child half must not remain protected merely because the
            # original unsplit node was protected.
            self._protected_node_ids.discard(child.id)
            if agent_id in self._active_agents:
                self._protect_agent(agent_id)
            self._recompute_protected_evictable_tokens()
        return new_node

    def _free_subtree(self, node: TreeNode) -> int:
        """Recursively free GPU memory and remove all descendants then the node.
        Returns number of tokens freed. Skips locked nodes."""
        if node.lock_ref < 0:
            raise RuntimeError(
                f"negative radix lock_ref in swap-out: node_id={node.id}, lock_ref={node.lock_ref}"
            )
        if node.lock_ref > 0:
            return 0

        freed = 0
        for child in list(node.children.values()):
            freed += self._free_subtree(child)

        if node.value is not None and len(node.value) > 0:
            self.token_to_kv_pool_allocator.free(node.value)
            freed += len(node.value)

        self._delete_leaf(node)
        self._record_remove_event(node)
        return freed

    def _swap_out_agent(self, agent_id: str) -> bool:
        """将 agent 的 system prompt KV 从 GPU 搬到 CPU，释放 GPU slot。"""
        s_a = self._agent_sys_prompt_len.get(agent_id, 0)
        if s_a <= 0:
            return True
        if getattr(self, "_topas_host_token_cap", None) is not None:
            from sglang.srt.managers.topas_host_warm_compat import enforce_swap_budget
            enforce_swap_budget(self, agent_id, s_a)

        prefix_nodes = self._find_agent_sys_prompt_nodes(agent_id, s_a)
        if not prefix_nodes:
            return True

        # Prefix nodes may be split by ordinary radix matching. Save a single
        # root-relative prefix key, not relative node.key fragments, then free
        # the whole agent branch (including cold request suffixes).
        agent_root = prefix_nodes[0]
        while agent_root.parent != self.root_node:
            agent_root = agent_root.parent

        stack = [agent_root]
        while stack:
            node = stack.pop()
            if node.lock_ref != 0:
                logger.debug(
                    "[ours_cache] swap-out deferred for locked agent=%s",
                    agent_id,
                )
                return False
            stack.extend(node.children.values())

        prefix_tokens = []
        prefix_values = []
        for node in prefix_nodes:
            if node.value is None or len(node.value) != len(node.key):
                return False
            prefix_tokens.extend(node.key.token_ids)
            prefix_values.append(node.value)
        if len(prefix_tokens) != s_a:
            return False

        entry = _SwappedAgentEntry(
            agent_id=agent_id,
            swap_out_time=time.monotonic(),
            node_snapshots=[
                (
                    RadixKey(list(prefix_tokens), agent_id),
                    self.token_to_kv_pool_allocator.get_cpu_copy(
                        torch.cat(prefix_values)
                    ),
                    s_a,
                )
            ],
        )
        if getattr(self, "_topas_host_token_cap", None) is not None:
            from sglang.srt.managers.topas_host_warm_compat import validate_pending_snapshot
            validate_pending_snapshot(self, agent_id, entry)
        self._free_subtree(agent_root)
        self._cpu_swap_cache[agent_id] = entry
        self._swap_out_count += 1
        self._swap_out_tokens += s_a
        self._swap_out_events_per_agent[agent_id] = (
            self._swap_out_events_per_agent.get(agent_id, 0) + 1
        )
        self._swap_out_tokens_per_agent[agent_id] = (
            self._swap_out_tokens_per_agent.get(agent_id, 0) + s_a
        )
        logger.debug("[ours_cache] swap-out agent=%s tokens=%d", agent_id, s_a)
        return True

    # ========================================================================
    # Swap-in：CPU → GPU，恢复到 radix tree
    # ========================================================================

    def _swap_in_agent(self, agent_id: str) -> bool:
        """将 agent 的 system prompt KV 从 CPU 恢复到 GPU。"""
        entry = self._cpu_swap_cache.get(agent_id)
        if entry is None:
            return False

        total_tokens = 0
        for node_key, kv_cpu, kv_len in entry.node_snapshots:
            if kv_len <= 0:
                continue

            new_indices = self.token_to_kv_pool_allocator.alloc(kv_len)
            if new_indices is None:
                self.evict(kv_len)
                new_indices = self.token_to_kv_pool_allocator.alloc(kv_len)
                if new_indices is None:
                    logger.warning(
                        "[ours_cache] swap-in failed: cannot alloc %d tokens "
                        "for agent=%s, falling back to prefill on next request",
                        kv_len, agent_id,
                    )
                    return False

            self.token_to_kv_pool_allocator.load_cpu_copy(kv_cpu, new_indices)

            matched_prefix_len = self.insert(node_key, new_indices)
            if matched_prefix_len > kv_len:
                raise RuntimeError(
                    "swap-in matched more KV than was allocated: "
                    f"agent={agent_id}, matched={matched_prefix_len}, allocated={kv_len}"
                )
            if matched_prefix_len > 0:
                self.token_to_kv_pool_allocator.free(
                    new_indices[:matched_prefix_len]
                )
            total_tokens += kv_len

        del self._cpu_swap_cache[agent_id]
        if total_tokens > 0:
            self._swap_in_count += 1
            self._swap_in_tokens += total_tokens
            self._swap_in_events_per_agent[agent_id] = (
                self._swap_in_events_per_agent.get(agent_id, 0) + 1
            )
            self._swap_in_tokens_per_agent[agent_id] = (
                self._swap_in_tokens_per_agent.get(agent_id, 0) + total_tokens
            )
            logger.debug(
                "[ours_cache] swap-in agent=%s tokens=%d",
                agent_id, total_tokens,
            )
        return total_tokens > 0

    # ========================================================================
    # 保护 / 解保护 agent 的 system prompt 路径
    # ========================================================================

    def _protect_agent(self, agent_id: str) -> None:
        s_a = self._agent_sys_prompt_len.get(agent_id, 0)
        if s_a <= 0:
            return
        nodes = self._find_agent_sys_prompt_nodes(agent_id, s_a)
        for node in nodes:
            if node.id not in self._protected_node_ids:
                self._protected_node_ids.add(node.id)
                if node.lock_ref == 0:
                    self._protected_evictable_tokens += len(node.key)

    def _unprotect_agent(self, agent_id: str) -> None:
        to_remove = set()
        for nid in self._protected_node_ids:
            node = self._find_node_by_id(nid)
            if node is None:
                to_remove.add(nid)
                continue
            ek = getattr(node.key, "extra_key", None) if node.key else None
            if ek == agent_id:
                to_remove.add(nid)
                if node.lock_ref == 0:
                    self._protected_evictable_tokens -= len(node.key)
        self._protected_node_ids -= to_remove
        self._protected_evictable_tokens = max(0, self._protected_evictable_tokens)

    def _find_agent_sys_prompt_nodes(self, agent_id: str, sys_len: int) -> list:
        return self._agent_sys_prefix_path(agent_id, sys_len, split_boundary=True) or []

    def _agent_sys_prefix_path(
        self, agent_id: str, sys_len: int, split_boundary: bool
    ) -> Optional[List[TreeNode]]:
        """Find the unique root-relative path for an agent system prefix.

        The radix tree can compact a system prompt together with request
        suffixes. Protection and swapping need an exact ``sys_len`` boundary,
        so callers that mutate cache state request a split at that boundary.
        """
        if sys_len <= 0:
            return None

        roots = [
            child
            for child in self.root_node.children.values()
            if getattr(child.key, "extra_key", None) == agent_id
        ]
        if len(roots) != 1:
            return None

        path = []
        node = roots[0]
        covered = 0
        while True:
            if node.value is None or len(node.value) != len(node.key):
                return None

            remaining = sys_len - covered
            if len(node.key) > remaining:
                if split_boundary:
                    node = self._split_node(node.key, node, remaining)
                path.append(node)
                return path

            path.append(node)
            covered += len(node.key)
            if covered == sys_len:
                return path

            children = [
                child
                for child in node.children.values()
                if getattr(child.key, "extra_key", None) == agent_id
            ]
            if len(children) != 1:
                return None
            node = children[0]

    def _find_node_by_id(self, node_id: int) -> Optional[TreeNode]:
        stack = [self.root_node]
        while stack:
            node = stack.pop()
            if node.id == node_id:
                return node
            for child in node.children.values():
                stack.append(child)
        return None

    def _count_agent_cached_tokens(self, agent_id: str) -> int:
        total = 0
        stack = [self.root_node]
        while stack:
            node = stack.pop()
            for child in node.children.values():
                ek = getattr(child.key, "extra_key", None) if child.key else None
                if ek == agent_id:
                    total += len(child.key)
                stack.append(child)
        return total

    # ========================================================================
    # _recompute_protected_evictable_tokens
    # ========================================================================

    def _recompute_protected_evictable_tokens(self):
        """Recompute from ground truth to fix drift from node splits/evictions."""
        total = 0
        live_ids = set()
        stack = [self.root_node]
        while stack:
            node = stack.pop()
            if node.id in self._protected_node_ids:
                live_ids.add(node.id)
                if node.lock_ref == 0:
                    total += len(node.key)
            for child in node.children.values():
                stack.append(child)
        self._protected_node_ids = live_ids
        self._protected_evictable_tokens = total

    def _recompute_tree_accounting(self) -> None:
        """Rebuild evictable_size_/protected_size_ counters from the radix tree."""
        evictable = 0
        protected = 0
        total_value_tokens = 0
        ghost_nodes = []
        stack = [self.root_node]
        while stack:
            node = stack.pop()
            if node != self.root_node:
                if node.lock_ref < 0:
                    raise RuntimeError(
                        "negative radix lock_ref detected during accounting: "
                        f"node_id={node.id}, lock_ref={node.lock_ref}"
                    )
                tok_key = len(node.key)
                tok_val = len(node.value) if node.value is not None else 0
                total_value_tokens += tok_val
                if tok_key != tok_val:
                    ghost_nodes.append((
                        node.id, tok_key, tok_val,
                        getattr(node.key, "extra_key", None),
                        node.lock_ref,
                    ))
                if node.lock_ref > 0:
                    protected += tok_key
                else:
                    evictable += tok_key
            for child in node.children.values():
                stack.append(child)
        if ghost_nodes:
            logger.debug(
                "[ours_cache] KEY/VALUE MISMATCH %d nodes: %s",
                len(ghost_nodes), ghost_nodes[:10],
            )
        self._last_tree_key_total = evictable + protected
        self._last_tree_value_total = total_value_tokens
        self.evictable_size_ = evictable
        self.protected_size_ = protected
        self._recompute_protected_evictable_tokens()

    def sync_accounting(self) -> None:
        """Public entry: resync all KV cache size counters before memory checks.

        如果 tree 中节点的 token 总数超过了 KV pool 物理容量减去
        allocator 可用量（即 tree 中存在幽灵节点），则强制驱逐多余的
        非保护、非锁定节点来恢复一致性。
        """
        self._recompute_tree_accounting()
        avail = self.token_to_kv_pool_allocator.available_size()
        max_total = self.token_to_kv_pool_allocator.size
        if not isinstance(avail, int) or not isinstance(max_total, int):
            # Unit-level tree tests may use a lightweight allocator mock.
            return
        if avail > max_total:
            raise RuntimeError(
                "KV allocator reports more free tokens than capacity: "
                f"available={avail}, capacity={max_total}"
            )
        key_total = getattr(self, "_last_tree_key_total", -1)
        val_total = getattr(self, "_last_tree_value_total", -1)
        logger.debug(
            "[ours_cache] sync_accounting: allocator_avail=%d "
            "tree_key_tokens=%d tree_value_tokens=%d "
            "evictable_=%d protected_=%d pet=%d",
            avail, key_total, val_total,
            self.evictable_size_, self.protected_size_,
            self._protected_evictable_tokens,
        )

        allocator_used = max_total - avail
        tree_total = self.evictable_size_ + self.protected_size_
        excess = tree_total - allocator_used
        if excess > 0:
            logger.debug(
                "[ours_cache] tree has %d MORE tokens than allocator_used "
                "(%d vs %d). Attempting healing eviction.",
                excess, tree_total, allocator_used,
            )
            self._heal_excess_nodes(excess)
            self._recompute_tree_accounting()
            logger.debug(
                "[ours_cache] after healing: evictable_=%d protected_=%d",
                self.evictable_size_, self.protected_size_,
            )

    def _heal_excess_nodes(self, excess: int) -> None:
        """移除多余的非锁定、非保护节点来恢复 tree/allocator 一致性。

        不对 node.value 调用 free()——因为幽灵节点的 value 可能已经被释放，
        再次 free 会导致 double-free 损坏 allocator。仅从 tree 中移除节点。
        代价是少量 KV pool 空间变成不可回收的，但在 idle 时不影响。
        """
        leaves = self._collect_leaves()
        heap = [
            (self.eviction_strategy.get_priority(n), n)
            for n in leaves
            if n != self.root_node and n.lock_ref == 0
            and n.id not in self._protected_node_ids
        ]
        heapq.heapify(heap)

        healed = 0
        while healed < excess and heap:
            _, node = heapq.heappop(heap)
            if node.lock_ref < 0:
                raise RuntimeError(
                    "negative radix lock_ref reached accounting repair: "
                    f"node_id={node.id}, lock_ref={node.lock_ref}"
                )
            if (node == self.root_node or node.lock_ref > 0
                    or node.id in self._protected_node_ids):
                continue
            tok = len(node.key)
            parent = node.parent
            self._delete_leaf(node)
            self._record_remove_event(node)
            healed += tok
            if parent and len(parent.children) == 0 and parent != self.root_node:
                heapq.heappush(
                    heap, (self.eviction_strategy.get_priority(parent), parent)
                )
        logger.debug("[ours_cache] healed %d excess tokens (removed from tree only)", healed)

    # ========================================================================
    # 覆盖 evictable_size / reserved_size
    # ========================================================================

    def evictable_size(self):
        base = super().evictable_size()
        return max(0, base - self._protected_evictable_tokens)

    def reserved_size(self) -> int:
        """Unlocked protected tokens hidden from normal eviction accounting."""
        return self._protected_evictable_tokens

    # ========================================================================
    # 覆盖 evict()：跳过 protected 节点
    # ========================================================================

    def evict(self, num_tokens: int):
        if self.disable:
            return

        leaves = self._collect_leaves()
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and eviction_heap:
            _priority, x = heapq.heappop(eviction_heap)

            if x == self.root_node:
                break
            if x.lock_ref < 0:
                raise RuntimeError(
                    "negative radix lock_ref reached eviction: "
                    f"node_id={x.id}, lock_ref={x.lock_ref}"
                )
            if x.lock_ref > 0:
                continue
            if x.id in self._protected_node_ids:
                continue

            freed = len(x.value)
            if self._is_agent_node(x):
                sp_overlap = self._sys_prompt_overlap(x)
                if sp_overlap > 0:
                    self._record_sys_prompt_eviction(
                        getattr(x.key, "extra_key", None), sp_overlap
                    )
            self.token_to_kv_pool_allocator.free(x.value)
            num_evicted += freed
            self._delete_leaf(x)

            if len(x.parent.children) == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            self._record_remove_event(x)

        self._evict_calls += 1
        self._evict_total_tokens += num_evicted
        self._recompute_tree_accounting()

    # ========================================================================
    # Emergency eviction
    # ========================================================================

    def emergency_evict_tier1(
        self, num_tokens: int, triggering_extra_keys: list
    ) -> int:
        self._ours_emergency_events += 1
        logger.warning(
            "[ours_cache] emergency evict: need=%d tokens, "
            "protected_evictable=%d, trigger_keys=%s",
            num_tokens, self._protected_evictable_tokens,
            triggering_extra_keys,
        )

        leaves = self._collect_leaves()
        non_protected = [
            n for n in leaves
            if n.id not in self._protected_node_ids
            and n != self.root_node
            and n.lock_ref == 0
        ]
        freed = self._evict_nodes_lru(non_protected, num_tokens)

        remain = num_tokens - freed
        if remain <= 0:
            self._ours_emergency_freed_tokens += freed
            return freed

        protected_leaves = [
            n for n in self._collect_leaves()
            if n.id in self._protected_node_ids
            and n != self.root_node
            and n.lock_ref == 0
        ]
        trigger_set = set(str(k) for k in triggering_extra_keys)

        non_trigger = [
            n for n in protected_leaves
            if (getattr(n.key, "extra_key", None) or "") not in trigger_set
        ]
        trigger = [
            n for n in protected_leaves
            if (getattr(n.key, "extra_key", None) or "") in trigger_set
        ]

        freed2 = self._evict_nodes_lru(non_trigger, remain)
        remain -= freed2
        if remain > 0:
            freed3 = self._evict_nodes_lru(trigger, remain)
            freed2 += freed3

        self._ours_emergency_freed_tokens += freed + freed2
        self._recompute_tree_accounting()
        return freed + freed2

    def should_emergency_downgrade_tier1(
        self, kv_pool_total_tokens: int, need_tokens: int
    ) -> bool:
        if need_tokens <= 0:
            return False
        non_protected_capacity = max(
            0, kv_pool_total_tokens - self._protected_evictable_tokens
        )
        return non_protected_capacity < need_tokens

    def _evict_nodes_lru(self, candidates: list, num_tokens: int) -> int:
        if num_tokens <= 0 or not candidates:
            return 0
        heap = [
            (self.eviction_strategy.get_priority(n), n) for n in candidates
        ]
        heapq.heapify(heap)
        evicted = 0
        while evicted < num_tokens and heap:
            _, node = heapq.heappop(heap)
            if node.lock_ref < 0:
                raise RuntimeError(
                    "negative radix lock_ref reached emergency eviction: "
                    f"node_id={node.id}, lock_ref={node.lock_ref}"
                )
            if node == self.root_node or node.lock_ref > 0:
                continue
            freed = len(node.value)
            if node.id in self._protected_node_ids:
                self._protected_node_ids.discard(node.id)
            parent = node.parent
            self.token_to_kv_pool_allocator.free(node.value)
            evicted += freed
            self._delete_leaf(node)
            self._record_remove_event(node)
            if parent and len(parent.children) == 0 and parent != self.root_node:
                heapq.heappush(
                    heap, (self.eviction_strategy.get_priority(parent), parent)
                )
        return evicted

    # ========================================================================
    # 覆盖 lock_ref
    # ========================================================================

    def inc_lock_ref(self, node: TreeNode):
        if self.disable:
            return 0
        walk = node
        while walk != self.root_node:
            if walk.lock_ref == 0 and walk.id in self._protected_node_ids:
                self._protected_evictable_tokens -= len(walk.key)
                self._protected_evictable_tokens = max(
                    0, self._protected_evictable_tokens
                )
            walk = walk.parent
        return super().inc_lock_ref(node)

    def dec_lock_ref(self, node: TreeNode):
        if self.disable:
            return 0
        self._validate_lock_ref_path(node)
        walk = node
        while walk != self.root_node:
            if walk.lock_ref == 1 and walk.id in self._protected_node_ids:
                self._protected_evictable_tokens += len(walk.key)
            walk = walk.parent
        return super().dec_lock_ref(node)

    # ========================================================================
    # 覆盖 cache insert 路径
    # ========================================================================

    def cache_finished_req(self, req):
        super().cache_finished_req(req)
        self._auto_protect_if_active(req)

    def cache_unfinished_req(self, req, chunked=False):
        super().cache_unfinished_req(req, chunked=chunked)
        self._auto_protect_if_active(req)

    def _auto_protect_if_active(self, req) -> None:
        ek = getattr(req, "extra_key", None)
        if not ek or str(ek) not in self._active_agents:
            return
        s_a = self._agent_sys_prompt_len.get(str(ek), 0)
        if s_a <= 0:
            return
        self._protect_agent(str(ek))
        self._recompute_tree_accounting()

    # ========================================================================
    # 统计接口
    # ========================================================================

    def get_evict_stats(self) -> dict:
        stats = super().get_evict_stats()
        per_agent = stats.setdefault("per_agent", {})
        observed_agents = (
            set(self._agent_sys_prompt_len.keys())
            | set(self._swap_out_events_per_agent.keys())
            | set(self._swap_in_events_per_agent.keys())
        )
        for aid in observed_agents:
            agent_stats = per_agent.setdefault(
                aid,
                {
                    "sys_prompt_evicted_events": 0,
                    "sys_prompt_evicted_tokens": 0,
                    "sys_prompt_reload_events": 0,
                    "sys_prompt_reload_tokens": 0,
                    "sys_prompt_len": int(self._agent_sys_prompt_len.get(aid, 0)),
                },
            )
            swap_out_events = int(self._swap_out_events_per_agent.get(aid, 0))
            swap_out_tokens = int(self._swap_out_tokens_per_agent.get(aid, 0))
            swap_in_events = int(self._swap_in_events_per_agent.get(aid, 0))
            swap_in_tokens = int(self._swap_in_tokens_per_agent.get(aid, 0))
            agent_stats["ours_swap_out_events"] = swap_out_events
            agent_stats["ours_swap_out_tokens"] = swap_out_tokens
            agent_stats["ours_swap_in_events"] = swap_in_events
            agent_stats["ours_swap_in_tokens"] = swap_in_tokens
            agent_stats["agent_prefix_evicted_events_including_swap"] = (
                int(agent_stats.get("sys_prompt_evicted_events", 0))
                + swap_out_events
            )
            agent_stats["agent_prefix_evicted_tokens_including_swap"] = (
                int(agent_stats.get("sys_prompt_evicted_tokens", 0))
                + swap_out_tokens
            )
            agent_stats["agent_prefix_reload_events_including_swap"] = (
                int(agent_stats.get("sys_prompt_reload_events", 0))
                + swap_in_events
            )
            agent_stats["agent_prefix_reload_tokens_including_swap"] = (
                int(agent_stats.get("sys_prompt_reload_tokens", 0))
                + swap_in_tokens
            )
        stats["ours_active_agents"] = sorted(self._active_agents)
        stats["ours_protected_nodes"] = len(self._protected_node_ids)
        stats["ours_protected_evictable_tokens"] = self._protected_evictable_tokens
        stats["ours_cpu_swap_agents"] = sorted(self._cpu_swap_cache.keys())
        stats["ours_swap_out_count"] = self._swap_out_count
        stats["ours_swap_in_count"] = self._swap_in_count
        stats["ours_swap_out_tokens"] = self._swap_out_tokens
        stats["ours_swap_in_tokens"] = self._swap_in_tokens
        stats["agent_prefix_evicted_events_including_swap"] = (
            int(stats.get("sys_prompt_evict_events", 0)) + self._swap_out_count
        )
        stats["agent_prefix_evicted_tokens_including_swap"] = (
            int(stats.get("sys_prompt_evicted_tokens", 0)) + self._swap_out_tokens
        )
        stats["agent_prefix_reload_events_including_swap"] = (
            sum(
                int(v.get("sys_prompt_reload_events", 0))
                for v in per_agent.values()
            )
            + self._swap_in_count
        )
        stats["agent_prefix_reload_tokens_including_swap"] = (
            sum(
                int(v.get("sys_prompt_reload_tokens", 0))
                for v in per_agent.values()
            )
            + self._swap_in_tokens
        )
        stats["ours_emergency_events"] = self._ours_emergency_events
        stats["ours_emergency_freed_tokens"] = self._ours_emergency_freed_tokens
        return stats

    def reset_evict_stats(self) -> None:
        super().reset_evict_stats()
        self._swap_out_count = 0
        self._swap_in_count = 0
        self._swap_out_tokens = 0
        self._swap_in_tokens = 0
        self._swap_out_events_per_agent.clear()
        self._swap_out_tokens_per_agent.clear()
        self._swap_in_events_per_agent.clear()
        self._swap_in_tokens_per_agent.clear()
        self._ours_emergency_events = 0
        self._ours_emergency_freed_tokens = 0
