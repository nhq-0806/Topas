from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, List, NamedTuple, Optional, Tuple

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
else:
    Req = Any  # Placeholder for Req type when not type checking


class MatchResult(NamedTuple):
    """Result of a prefix match operation.

    Attributes:
        device_indices  :   Indices of the KV cache on the device matched by common prefix.
        last_device_node:   The last TreeNode on the device that was matched.
        last_host_node  :   The last TreeNode on the host that was matched.
                            Note that if HiCache is not enabled,
                            this **must** be the same as `last_device_node`.
        host_hit_length :   Length of the KV cache hit on the host, if applicable.
                            0 if HiCache is not enabled.
    """

    device_indices: torch.Tensor
    last_device_node: Any
    last_host_node: Any
    host_hit_length: int = 0


class BasePrefixCache(ABC):
    """Cache can be indexed by either rid or key."""

    # RadixCache returns an accounting delta from inc_lock_ref(); only the SWA
    # cache returns an opaque token that must be supplied to dec_lock_ref().
    uses_req_lock_token = False

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def match_prefix(self, key: Any, **kwargs) -> MatchResult:
        pass

    @abstractmethod
    def cache_finished_req(self, req: Req, **kwargs):
        pass

    @abstractmethod
    def cache_unfinished_req(self, req: Req, **kwargs):
        pass

    @abstractmethod
    def evict(self, num_tokens: int):
        pass

    @abstractmethod
    def inc_lock_ref(self, node: Any):
        pass

    @abstractmethod
    def dec_lock_ref(self, node: Any, swa_uuid_for_lock: Optional[str] = None):
        pass

    def acquire_req_lock(self, req: Req, node: Any):
        """Acquire and record the persistent cache lock owned by ``req``.

        A request may re-run prefix matching while it is chunked, so
        ``req.last_node`` is not a stable release handle.  Keep the actual
        acquired node (and the optional SWA lock token) separately and make
        the acquire/release pair explicit.
        """
        if getattr(req, "_prefix_lock_held", False):
            raise RuntimeError(
                "request already owns a prefix-cache lock; "
                "release it before acquiring another one"
            )

        lock_token = self.inc_lock_ref(node)
        req._prefix_lock_held = True
        req._prefix_lock_node = node
        req._prefix_lock_token = lock_token
        if self.uses_req_lock_token and hasattr(req, "swa_uuid_for_lock"):
            req.swa_uuid_for_lock = lock_token
        return lock_token

    def release_req_lock(self, req: Req) -> bool:
        """Release the persistent cache lock recorded for ``req`` once.

        Returns ``False`` when the request does not own a lock.  Cleanup paths
        use this as an idempotent safety boundary: a second release must not
        decrement a radix node below zero and corrupt allocator ownership.
        """
        if not getattr(req, "_prefix_lock_held", False):
            return False

        node = getattr(req, "_prefix_lock_node", None)
        lock_token = getattr(req, "_prefix_lock_token", None)
        try:
            if self.uses_req_lock_token:
                self.dec_lock_ref(node, lock_token)
            else:
                self.dec_lock_ref(node)
        except RuntimeError as exc:
            raise RuntimeError(
                "prefix-cache request-lock release failed: "
                f"rid={getattr(req, 'rid', None)!r}, "
                f"agent={getattr(req, 'extra_key', None)!r}, "
                f"node_id={getattr(node, 'id', None)!r}; {exc}"
            ) from exc

        req._prefix_lock_held = False
        req._prefix_lock_node = None
        req._prefix_lock_token = None
        if self.uses_req_lock_token and hasattr(req, "swa_uuid_for_lock"):
            req.swa_uuid_for_lock = None
        return True

    def evictable_size(self):
        return 0

    def full_evictable_size(self):
        return 0

    def swa_evictable_size(self):
        return 0

    def protected_size(self):
        return 0

    def full_protected_size(self):
        return 0

    def swa_protected_size(self):
        return 0

    def total_size(self):
        raise NotImplementedError()

    def pretty_print(self):
        raise NotImplementedError()

    def init_load_back(
        self,
        last_host_node: Any,
        host_hit_length: int,
    ) -> Tuple[torch.Tensor, Any]:
        """
        Preparing KV cache loading from host to device.
        """
        raise NotImplementedError()

    def ready_to_load_host_cache(self) -> Any:
        """
        Notify the cache controller to start the KV cache loading
        """
        raise NotImplementedError()

    def check_hicache_events(self) -> Any:
        """
        Check HiCache related activities to update radix tree and synchronize across TP workers if needed
        """
        raise NotImplementedError()

    def take_events(self):
        return []
