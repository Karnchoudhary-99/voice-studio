"""Voice similarity matrix: how alike are the voices in the library?

A library grows quietly — the same speaker added twice under different
names, two recordings of one person drifting apart, a new voice that
turns out to be a near-twin of an old one. The matrix answers all of
that at a glance: every voice compared against every other voice with
the same cosine similarity the analysis stage already measures
(same-speaker ~0.96, cross-speaker 0.60-0.74 on the synthetic voices).

On top of the raw table the module reports:

- the nearest neighbour of every voice (its closest other voice),
- duplicate clusters — groups of voices linked by a similarity at or
  above the threshold, found with union-find so a chain like
  A~B, B~C still lands in one cluster even when A and C sit just
  below the threshold of each other.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from voice_studio.analyze import SpeakerProfile
from voice_studio.embedding import cosine_similarity
from voice_studio.library import LibraryEntry, VoiceLibrary

# Same default as ``VoiceLibrary.find_duplicates``: a similarity this
# high usually means the same speaker was added twice under two names.
DEFAULT_MATRIX_THRESHOLD = 0.95


def similarity_matrix(entries: list[LibraryEntry]) -> dict[str, dict[str, float]]:
    """Pairwise cosine similarities, keyed by voice name.

    Names are sorted (case-insensitive); the table is symmetric and
    the diagonal is exactly 1.0. An empty library gives an empty
    table, a single voice gives a 1x1 table.
    """
    names = sorted((entry.name for entry in entries), key=str.lower)
    by_name = {entry.name: entry for entry in entries}
    table: dict[str, dict[str, float]] = {}
    for first in names:
        row: dict[str, float] = {}
        for second in names:
            if first == second:
                row[second] = 1.0
            elif second in table:
                # Symmetric: reuse the value already computed.
                row[second] = table[second][first]
            else:
                row[second] = float(
                    cosine_similarity(
                        by_name[first].profile.embedding,
                        by_name[second].profile.embedding,
                    )
                )
        table[first] = row
    return table


def nearest_neighbours(
    matrix: dict[str, dict[str, float]], name: str, top_n: int = 3
) -> list[tuple[str, float]]:
    """The voices most similar to ``name``, highest similarity first.

    The voice itself is excluded. Raises ``KeyError`` for an unknown
    name and ``ValueError`` for a ``top_n`` below 1.
    """
    if name not in matrix:
        raise KeyError(f"no voice {name!r} in the matrix")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    others = sorted(
        ((other, score) for other, score in matrix[name].items() if other != name),
        key=lambda item: item[1],
        reverse=True,
    )
    return others[:top_n]


def find_clusters(
    matrix: dict[str, dict[str, float]], threshold: float
) -> list[list[str]]:
    """Groups of voices linked by a similarity at or above ``threshold``.

    Union-find over the above-threshold pairs, so chains collapse
    into one cluster. Singletons are dropped — a cluster only exists
    when at least two voices are linked. Clusters come out largest
    first, then alphabetically; names inside a cluster are sorted.
    Raises ``ValueError`` for a threshold outside [0, 1].
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    names = sorted(matrix, key=str.lower)
    parent = {name: name for name in names}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            if matrix[first][second] >= threshold:
                root_first, root_second = find(first), find(second)
                if root_first != root_second:
                    parent[root_second] = root_first
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(find(name), []).append(name)
    clusters = [sorted(group) for group in groups.values() if len(group) > 1]
    clusters.sort(key=lambda group: (-len(group), [name.lower() for name in group]))
    return clusters


@dataclass
class MatrixReport:
    """One similarity-matrix run over the whole library."""

    names: list[str]
    matrix: dict[str, dict[str, float]]
    threshold: float
    clusters: list[list[str]] = field(default_factory=list)

    @property
    def n_voices(self) -> int:
        return len(self.names)

    @property
    def n_pairs(self) -> int:
        return self.n_voices * (self.n_voices - 1) // 2

    @property
    def mean_similarity(self) -> float:
        """Mean off-diagonal similarity, or 0.0 when fewer than 2 voices."""
        if self.n_pairs == 0:
            return 0.0
        total = sum(
            self.matrix[first][second]
            for i, first in enumerate(self.names)
            for second in self.names[i + 1 :]
        )
        return total / self.n_pairs

    @property
    def most_similar_pair(self) -> tuple[str, str, float] | None:
        """The highest-similarity distinct pair, or ``None`` if < 2 voices."""
        best: tuple[str, str, float] | None = None
        for i, first in enumerate(self.names):
            for second in self.names[i + 1 :]:
                score = self.matrix[first][second]
                if best is None or score > best[2]:
                    best = (first, second, score)
        return best

    def nearest(self, name: str, top_n: int = 3) -> list[tuple[str, float]]:
        return nearest_neighbours(self.matrix, name, top_n=top_n)

    def headline(self) -> str:
        if self.n_voices == 0:
            return "Similarity matrix: library is empty"
        pair = self.most_similar_pair
        pair_text = (
            f", closest pair {pair[0]!r} ~ {pair[1]!r} at {pair[2]:.3f}"
            if pair is not None
            else ""
        )
        cluster_text = (
            f", {len(self.clusters)} duplicate cluster(s)"
            if self.clusters
            else ", no duplicate clusters"
        )
        return (
            f"Similarity matrix: {self.n_voices} voice(s), "
            f"{self.n_pairs} pair(s), mean similarity {self.mean_similarity:.3f}"
            f"{pair_text}{cluster_text}"
        )

    def to_dict(self) -> dict:
        return {
            "voices": self.names,
            "threshold": self.threshold,
            "matrix": self.matrix,
            "mean_similarity": self.mean_similarity,
            "most_similar_pair": (
                list(self.most_similar_pair) if self.most_similar_pair else None
            ),
            "clusters": self.clusters,
            "nearest_neighbours": {
                name: [
                    [other, score] for other, score in self.nearest(name, top_n=3)
                ]
                for name in self.names
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def build_matrix_report(
    library: VoiceLibrary, threshold: float = DEFAULT_MATRIX_THRESHOLD
) -> MatrixReport:
    """Build the similarity matrix for every voice in ``library``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    entries = library.list_voices()
    names = [entry.name for entry in entries]
    matrix = similarity_matrix(entries)
    return MatrixReport(
        names=names,
        matrix=matrix,
        threshold=threshold,
        clusters=find_clusters(matrix, threshold),
    )


def build_matrix_from_profiles(
    profiles: list[SpeakerProfile], threshold: float = DEFAULT_MATRIX_THRESHOLD
) -> MatrixReport:
    """Build a matrix directly from profiles (no library on disk).

    Handy for tests and for comparing a fresh set of profiles before
    they are added to the library. Profile names must be unique.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    seen = {profile.name for profile in profiles}
    if len(seen) != len(profiles):
        raise ValueError("profile names must be unique")
    entries = [
        LibraryEntry(profile=profile, tags=[], notes="") for profile in profiles
    ]
    names = sorted((entry.name for entry in entries), key=str.lower)
    matrix = similarity_matrix(entries)
    return MatrixReport(
        names=names,
        matrix=matrix,
        threshold=threshold,
        clusters=find_clusters(matrix, threshold),
    )


def format_matrix_report(report: MatrixReport) -> str:
    """Render the report as Markdown: table, neighbours, clusters."""
    lines = [
        "# Voice Similarity Matrix",
        "",
        f"- Voices: {report.n_voices}",
        f"- Pairs compared: {report.n_pairs}",
        f"- Mean similarity: {report.mean_similarity:.3f}",
    ]
    pair = report.most_similar_pair
    if pair is not None:
        lines.append(
            f"- Closest pair: {pair[0]!r} ~ {pair[1]!r} at {pair[2]:.3f}"
        )
    lines.append(f"- Duplicate threshold: {report.threshold:.2f}")
    lines.append("")
    if not report.names:
        lines.append("The library is empty — analyse a reference clip first.")
        return "\n".join(lines) + "\n"
    header = "| Voice |" + "".join(f" {name} |" for name in report.names)
    divider = "| --- |" + "".join(" --- |" for _ in report.names)
    lines.extend([header, divider])
    for first in report.names:
        cells = "".join(
            f" {report.matrix[first][second]:.3f} |" for second in report.names
        )
        lines.append(f"| {first} |{cells}")
    lines.append("")
    lines.append("## Nearest neighbours")
    lines.append("")
    for name in report.names:
        neighbours = report.nearest(name, top_n=3)
        if not neighbours:
            lines.append(f"- {name}: (only voice in the library)")
            continue
        joined = ", ".join(f"{other} ({score:.3f})" for other, score in neighbours)
        lines.append(f"- {name}: {joined}")
    lines.append("")
    lines.append("## Duplicate clusters")
    lines.append("")
    if not report.clusters:
        lines.append(
            f"No clusters at threshold {report.threshold:.2f} — no two voices "
            "are that similar."
        )
    else:
        for cluster in report.clusters:
            lines.append(f"- {', '.join(cluster)}")
    return "\n".join(lines) + "\n"
