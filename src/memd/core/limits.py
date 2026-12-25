"""Limits that both sides of the REST API apply. This module imports
nothing, so the client can share a value without the server package."""

# the longest `query` of search, find_ids and forget (code points). The
# engine's own cap (memd.engine.memory.MAX_QUERY_CHARS) is larger: it guards
# the embedder, this one guards the request.
REST_MAX_QUERY_CHARS = 10_000
