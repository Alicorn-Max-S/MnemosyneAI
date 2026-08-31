"""Disjoint-set (union-find) for similarity clustering.

Shared by batch dedup and the anti-sycophancy topic-diversity cap. Both cluster
a few dozen embeddings by pairwise cosine, which does not justify a graph
dependency — this is the whole algorithm in forty lines.
"""


class UnionFind:
    """Disjoint-set with path compression and union by rank."""

    def __init__(self, elements: list[str]) -> None:
        """Initialize each element as its own root."""
        self._parent: dict[str, str] = {e: e for e in elements}
        self._rank: dict[str, int] = {e: 0 for e in elements}

    def find(self, x: str) -> str:
        """Find the root of x, compressing the path along the way."""
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # Second pass repoints every node on the path straight at the root.
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, x: str, y: str) -> None:
        """Merge the sets containing x and y by rank."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self._rank[rx] < self._rank[ry]:
            rx, ry = ry, rx
        self._parent[ry] = rx
        if self._rank[rx] == self._rank[ry]:
            self._rank[rx] += 1

    def groups(self) -> dict[str, list[str]]:
        """Return {root: members} for every disjoint set.

        Members keep the order the elements were given in, so a caller that
        passed a score-sorted list gets score-sorted clusters back.
        """
        clusters: dict[str, list[str]] = {}
        for element in self._parent:
            clusters.setdefault(self.find(element), []).append(element)
        return clusters
