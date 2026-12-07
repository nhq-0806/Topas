# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""
Research baseline2 cache – soft Tier-1 pinning.

Design:
  - Tier-1: system-prompt prefix nodes – excluded from normal eviction.
    Their tokens are hidden from evictable_size() so the scheduler's
    admission control sees a smaller pool and naturally limits batch size.
  - Tier-2: everything else – evicted by LRU as usual.
  - Normal evict() ONLY touches Tier-2.
  - emergency_evict_tier1() is the absolute last-resort path, called by
    alloc_token_slots when a single request cannot fit even after ALL
    Tier-2 is exhausted.  Three strategies: lru | front | minagent.

NOTE: only works with the Python RadixCache code path.
"""

from __future__ import annotations

import heapq
import json
import logging
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Set

import torch

from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode

logger = logging.getLogger(__name__)


class RadixCacheWithPin(RadixCache):
    """RadixCache with soft Tier-1 pinning for research baseline2."""

    def __init__(self, *args, **kwargs):
        # Must init before super().__init__() because it calls self.reset()
        # which is overridden and references these attributes.
        self._tier1_node_ids: Set[int] = set()
        self._tier1_node_extra_key: Dict[int, str] = {}
        self._tier1_total_tokens: int = 0
        self._tier1_evictable_tokens: int = 0
        self._evict_stats = self._empty_evict_stats()

        super().__init__(*args, **kwargs)

        self._front_predecessors = self._load_front_predecessor_map()
        self._tier1_fallback_policy = (
            os.environ.get("SGLANG_RESEARCH_PIN_TIER1_FALLBACK", "lru")
            .strip()
            .lower()
        )
        if self._tier1_fallback_policy not in {"lru", "front", "minagent"}:
            logger.warning(
                "Unknown SGLANG_RESEARCH_PIN_TIER1_FALLBACK=%r, fallback to lru",
                self._tier1_fallback_policy,
            )
            self._tier1_fallback_policy = "lru"

        self._last_pin_debug: dict = {}
        self._last_evict_debug: dict = {}
        self._evict_stats = self._empty_evict_stats()

    @staticmethod
    def _empty_evict_stats() -> dict:
        return {
            "evict_calls": 0,
            "emergency_calls": 0,
            "tier2_evicted_tokens": 0,
            "tier1_evicted_tokens": 0,
            "sys_prompt_evicted_tokens": 0,
            "sys_prompt_evict_events": 0,
        }

    def get_evict_stats(self) -> dict:
        s = dict(self._evict_stats)
        total = s["tier2_evicted_tokens"] + s["tier1_evicted_tokens"]
        s["total_evicted_tokens"] = total
        s["tier1_evict_ratio"] = (
            float(s["tier1_evicted_tokens"]) / total if total > 0 else 0.0
        )
        # Per-agent sys-prompt eviction & reload stats are maintained in the
        # base RadixCache attributes (populated by _record_sys_prompt_eviction
        # and record_admission_match). Surface them in the same shape used by
        # the base RadixCache.get_evict_stats().
        per_agent: Dict[str, Dict[str, int]] = {}
        observed_eks = (
            set(self._agent_sys_prompt_len.keys())
            | set(getattr(self, "_evict_sys_prompt_events_per_agent", {}))
            | set(getattr(self, "_reload_sys_prompt_events_per_agent", {}))
        )
        for ek in observed_eks:
            per_agent[ek] = {
                "sys_prompt_evicted_events": int(
                    getattr(self, "_evict_sys_prompt_events_per_agent", {}).get(ek, 0)
                ),
                "sys_prompt_evicted_tokens": int(
                    getattr(self, "_evict_sys_prompt_tokens_per_agent", {}).get(ek, 0)
                ),
                "sys_prompt_reload_events": int(
                    getattr(self, "_reload_sys_prompt_events_per_agent", {}).get(ek, 0)
                ),
                "sys_prompt_reload_tokens": int(
                    getattr(self, "_reload_sys_prompt_tokens_per_agent", {}).get(ek, 0)
                ),
                "sys_prompt_len": int(self._agent_sys_prompt_len.get(ek, 0)),
            }
        s["per_agent"] = per_agent
        s["sys_prompt_evicted_tokens"] = int(
            getattr(self, "_evict_sys_prompt_tokens", s.get("sys_prompt_evicted_tokens", 0))
        )
        s["sys_prompt_evict_events"] = int(
            getattr(self, "_evict_sys_prompt_events", s.get("sys_prompt_evict_events", 0))
        )
        return s

    def reset_evict_stats(self) -> None:
        self._evict_stats = self._empty_evict_stats()
        # Also reset per-agent counters maintained on the base RadixCache.
        if hasattr(super(), "reset_evict_stats"):
            super().reset_evict_stats()

    def reset(self):
        super().reset()
        self._tier1_node_ids.clear()
        self._tier1_node_extra_key.clear()
        self._tier1_total_tokens = 0
        self._tier1_evictable_tokens = 0
        self._evict_stats = self._empty_evict_stats()

    # ── DAG predecessors for "front" strategy ─────────────────────────

    @staticmethod
    def _load_front_predecessor_map() -> Dict[str, List[str]]:
        env_val = os.environ.get("SGLANG_RESEARCH_FRONT_PREDECESSORS", "").strip()
        if env_val:
            try:
                raw = json.loads(env_val)
                if isinstance(raw, dict):
                    out: Dict[str, List[str]] = {}
                    for k, v in raw.items():
                        if isinstance(k, str) and isinstance(v, list):
                            out[k] = [str(x) for x in v if isinstance(x, str)]
                    if out:
                        return out
            except Exception:
                logger.warning(
                    "Failed to parse SGLANG_RESEARCH_FRONT_PREDECESSORS, use defaults."
                )
        return {
            "agentA": [],
            "agentB": [],
            "agentC": ["agentA"],
            "agentD": ["agentA"],
            "agentE": ["agentB"],
            "agentF": ["agentB"],
            "agentG": ["agentC", "agentD"],
            "agentH": ["agentE", "agentG"],
            "agentI": ["agentH"],
            "agentJ": ["agentF", "agentI"],
        }

    # ── Helpers ───────────────────────────────────────────────────────

    def _is_tier1(self, node: TreeNode) -> bool:
        return node.id in self._tier1_node_ids

    # ── Lock-ref overrides: track Tier-1 evictable tokens accurately ─

    def inc_lock_ref(self, node: TreeNode):
        if self.disable:
            return 0
        walk = node
        while walk != self.root_node:
            if walk.lock_ref == 0 and self._is_tier1(walk):
                self._tier1_evictable_tokens -= len(walk.key)
            walk = walk.parent
        return super().inc_lock_ref(node)

    def dec_lock_ref(self, node: TreeNode):
        if self.disable:
            return 0
        walk = node
        while walk != self.root_node:
            if walk.lock_ref == 1 and self._is_tier1(walk):
                self._tier1_evictable_tokens += len(walk.key)
            walk = walk.parent
        return super().dec_lock_ref(node)

    # ── Size reporting ────────────────────────────────────────────────

    def evictable_size(self):
        """Tier-2 only: scheduler sees reduced capacity → limits batch size."""
        return max(0, self.evictable_size_ - self._tier1_evictable_tokens)

    def reserved_size(self) -> int:
        """Tier-1 unlocked tokens hidden from normal eviction accounting."""
        return self._tier1_evictable_tokens

    def non_tier1_pool_capacity(self, kv_pool_total_tokens: int) -> int:
        """Max tokens usable for non-Tier-1 KV if Tier-1 were fully freed."""
        return max(0, int(kv_pool_total_tokens) - self._tier1_total_tokens)

    def should_emergency_downgrade_tier1(
        self, kv_pool_total_tokens: int, need_tokens: int
    ) -> bool:
        """
        True only when the entire non-Tier-1 portion of the KV pool is
        strictly smaller than ``need_tokens``.

        Interpretation: even if all Tier-2 (dynamic) cache were evicted and
        all running requests released their non-Tier-1 KV, there would still
        not be enough physical space for this allocation.  Only then may we
        evict Tier-1 (agent system prompts).
        """
        if need_tokens <= 0:
            return False
        return self.non_tier1_pool_capacity(kv_pool_total_tokens) < need_tokens

    # ── Pin API ───────────────────────────────────────────────────────

    def pin_prefix_tokens(self, extra_key: str, token_ids: List[int]) -> int:
        root_children_keys = list(self.root_node.children.keys())
        key = RadixKey(token_ids=list(token_ids), extra_key=extra_key)
        child_key_preview = self.get_child_key_fn(key) if len(key) > 0 else "N/A"
        mr = self.match_prefix(key)
        matched_len = len(mr.device_indices) if mr.device_indices is not None else 0
        node: TreeNode = mr.last_device_node
        is_root = node == self.root_node

        self._last_pin_debug = {
            "extra_key": extra_key,
            "token_len": len(token_ids),
            "token_head": token_ids[:8],
            "child_key": str(child_key_preview),
            "root_has_child": child_key_preview in self.root_node.children,
            "root_children_head": [str(k) for k in root_children_keys[:8]],
            "matched_len": matched_len,
            "is_root": is_root,
            "tree_total_size": self.total_size(),
        }

        n = 0
        while node is not None and node != self.root_node:
            if node.id not in self._tier1_node_ids:
                self._tier1_node_ids.add(node.id)
                self._tier1_node_extra_key[node.id] = str(extra_key)
                tok = len(node.key)
                self._tier1_total_tokens += tok
                if node.lock_ref == 0:
                    self._tier1_evictable_tokens += tok
                n += 1
            node = node.parent

        logger.info(
            "RadixCacheWithPin: pinned %d nodes for extra_key=%r "
            "prefix_len=%d tier1_total=%d tier1_evictable=%d",
            n,
            extra_key,
            len(token_ids),
            self._tier1_total_tokens,
            self._tier1_evictable_tokens,
        )
        return n

    # ── Normal eviction: Tier-2 only ─────────────────────────────────

    def evict(self, num_tokens: int):
        """Normal path: ONLY evict Tier-2 nodes. Never touches Tier-1."""
        if self.disable:
            return
        leaves = self._collect_leaves()
        tier2 = [n for n in leaves if not self._is_tier1(n)]
        evicted = self._evict_tier2(tier2, num_tokens)
        self._evict_stats["evict_calls"] += 1
        self._evict_stats["tier2_evicted_tokens"] += evicted
        self._last_evict_debug = {
            "emergency": False,
            "requested_tokens": num_tokens,
            "tier2_evicted_tokens": evicted,
            "tier1_evicted_tokens": 0,
            "tier1_strategy": self._tier1_fallback_policy,
            "tier1_nodes_total": len(self._tier1_node_ids),
            "tier1_total_tokens": self._tier1_total_tokens,
        }

    def _evict_tier2(self, candidates: List[TreeNode], num_tokens: int) -> int:
        """Evict Tier-2 leaf nodes by LRU, cascading to parents (skip Tier-1)."""
        if num_tokens <= 0 or not candidates:
            return 0
        heap = [(self.eviction_strategy.get_priority(n), n) for n in candidates]
        heapq.heapify(heap)
        evicted = 0
        while evicted < num_tokens and heap:
            _, node = heapq.heappop(heap)
            if node == self.root_node or node.lock_ref > 0:
                continue
            if self._is_tier1(node):
                continue
            parent = node.parent
            evicted += self._free_node(node)
            if (
                parent is not None
                and len(parent.children) == 0
                and parent != self.root_node
                and not self._is_tier1(parent)
            ):
                heapq.heappush(
                    heap, (self.eviction_strategy.get_priority(parent), parent)
                )
        return evicted

    # ── Emergency Tier-1 eviction (absolute last resort) ─────────────

    def emergency_evict_tier1(
        self, num_tokens: int, triggering_extra_keys: List[str]
    ) -> int:
        """
        Called ONLY when alloc fails after normal Tier-2 eviction.
        Sweeps remaining Tier-2 first, then applies Tier-1 strategy.
        """
        leaves = self._collect_leaves()
        tier2 = [n for n in leaves if not self._is_tier1(n)]
        freed = self._evict_tier2(tier2, num_tokens)

        remain = num_tokens - freed
        if remain <= 0:
            self._record_emergency_debug(num_tokens, freed, 0, triggering_extra_keys)
            return freed

        if self._tier1_fallback_policy == "front":
            t1 = self._emergency_front(remain, triggering_extra_keys)
        elif self._tier1_fallback_policy == "minagent":
            t1 = self._emergency_minagent(remain)
        else:
            t1 = self._emergency_lru(remain)

        self._evict_stats["emergency_calls"] += 1
        self._evict_stats["tier2_evicted_tokens"] += freed
        self._record_emergency_debug(num_tokens, freed, t1, triggering_extra_keys)
        return freed + t1

    def _collect_tier1_leaves(self) -> List[TreeNode]:
        return [n for n in self._collect_leaves() if self._is_tier1(n)]

    def _evict_tier1_nodes(
        self, candidates: List[TreeNode], num_tokens: int
    ) -> int:
        if num_tokens <= 0 or not candidates:
            return 0
        heap = [(self.eviction_strategy.get_priority(n), n) for n in candidates]
        heapq.heapify(heap)
        evicted = 0
        while evicted < num_tokens and heap:
            _, node = heapq.heappop(heap)
            if node == self.root_node or node.lock_ref > 0:
                continue
            parent = node.parent
            evicted += self._free_node(node)
            if parent and len(parent.children) == 0 and parent != self.root_node:
                heapq.heappush(
                    heap, (self.eviction_strategy.get_priority(parent), parent)
                )
        return evicted

    # ── Three Tier-1 emergency strategies ─────────────────────────────

    def _emergency_lru(self, num_tokens: int) -> int:
        """Evict Tier-1 nodes by LRU."""
        return self._evict_tier1_nodes(self._collect_tier1_leaves(), num_tokens)

    def _emergency_front(
        self, num_tokens: int, triggering_extra_keys: List[str]
    ) -> int:
        """Evict Tier-1 nodes belonging to DAG predecessors of the triggering agent."""
        preferred: Set[str] = set()
        for ek in triggering_extra_keys:
            preferred.update(self._front_predecessors.get(ek, []))

        candidates = self._collect_tier1_leaves()
        if not preferred:
            return self._evict_tier1_nodes(candidates, num_tokens)

        preferred_list = list(preferred)
        random.shuffle(preferred_list)

        evicted = 0
        for agent in preferred_list:
            if evicted >= num_tokens:
                break
            agent_nodes = [
                n
                for n in candidates
                if self._tier1_node_extra_key.get(n.id) == agent
            ]
            evicted += self._evict_tier1_nodes(agent_nodes, num_tokens - evicted)
            candidates = self._collect_tier1_leaves()

        if evicted < num_tokens:
            evicted += self._evict_tier1_nodes(
                self._collect_tier1_leaves(), num_tokens - evicted
            )
        return evicted

    def _emergency_minagent(self, num_tokens: int) -> int:
        """Evict the fewest agents whose total tokens cover the deficit."""
        candidates = self._collect_tier1_leaves()
        if not candidates:
            return 0

        by_agent: Dict[str, List[TreeNode]] = defaultdict(list)
        for n in candidates:
            agent = self._tier1_node_extra_key.get(n.id, "unknown")
            by_agent[agent].append(n)

        agents_by_cap = sorted(
            ((a, sum(len(n.value) for n in ns)) for a, ns in by_agent.items()),
            key=lambda x: x[1],
            reverse=True,
        )

        selected: Set[str] = set()
        covered = 0
        for agent, cap in agents_by_cap:
            selected.add(agent)
            covered += cap
            if covered >= num_tokens:
                break

        evicted = 0
        for agent in selected:
            if evicted >= num_tokens:
                break
            evicted += self._evict_tier1_nodes(
                by_agent[agent], num_tokens - evicted
            )

        if evicted < num_tokens:
            evicted += self._evict_tier1_nodes(
                self._collect_tier1_leaves(), num_tokens - evicted
            )
        return evicted

    # ── Internal ──────────────────────────────────────────────────────

    def _free_node(self, node: TreeNode) -> int:
        freed = len(node.value)
        sp_overlap = self._sys_prompt_overlap(node)
        if node.id in self._tier1_node_ids:
            tok = len(node.key)
            self._tier1_node_ids.discard(node.id)
            self._tier1_node_extra_key.pop(node.id, None)
            self._tier1_total_tokens -= tok
            if node.lock_ref == 0:
                self._tier1_evictable_tokens -= tok
            self._evict_stats["tier1_evicted_tokens"] += freed
        if sp_overlap > 0:
            self._evict_stats["sys_prompt_evicted_tokens"] += sp_overlap
            self._evict_stats["sys_prompt_evict_events"] += 1
            # Mirror per-agent counters on the base RadixCache attributes so
            # downstream consumers see the same per_agent schema as baseline LRU.
            self._record_sys_prompt_eviction(
                getattr(node.key, "extra_key", None), sp_overlap
            )
            self._evict_sys_prompt_tokens += sp_overlap
            self._evict_sys_prompt_events += 1
        self.token_to_kv_pool_allocator.free(node.value)
        self._delete_leaf(node)
        self._record_remove_event(node)
        return freed

    def _record_emergency_debug(self, requested, t2_freed, t1_freed, keys):
        self._last_evict_debug = {
            "emergency": True,
            "requested_tokens": requested,
            "tier2_freed": t2_freed,
            "tier1_freed": t1_freed,
            "tier1_strategy": self._tier1_fallback_policy,
            "triggering_extra_keys": keys,
            "tier1_nodes_remaining": len(self._tier1_node_ids),
            "tier1_tokens_remaining": self._tier1_total_tokens,
        }
