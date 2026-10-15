"""DuckDB analytics over the processed Parquet dataset.

The processed dataset is a plain hive-partitioned Parquet tree, so any engine can
read it -- but DuckDB makes the analytical slicing genuinely pleasant: nested
``objects`` lists can be unnested in SQL, the partition pruning is automatic and
the whole thing runs in-process with no server.

:data:`QUERIES` is the single source of truth for the named analytical queries
that the ``query`` subcommand, the tests and ``scripts/run_evaluation.py`` all
execute, so the numbers in the README cannot drift from the code.
"""

from __future__ import annotations

import json
import os
from typing import Any

__all__ = [
    "dataset_glob",
    "connect",
    "create_view",
    "QUERIES",
    "run_query",
    "run_all",
    "slice_dataset",
    "render_markdown",
    "register_cli",
    "cmd_query",
    "cmd_slice",
]


def dataset_glob(out_dir: str) -> str:
    """Glob that matches every Parquet file in a dataset directory."""
    return os.path.join(os.path.abspath(out_dir), "**", "*.parquet")


def connect(out_dir: str, threads: int | None = None):
    """Open a DuckDB connection with the dataset exposed as the ``records`` view.

    Hive partitioning is deliberately *disabled*: the partition keys
    (``segment_bucket``, ``camera``) are already columns inside every file, and
    re-deriving them from the path would collide with them.
    """
    import duckdb

    con = duckdb.connect(database=":memory:")
    if threads:
        con.execute(f"PRAGMA threads={int(threads)}")
    create_view(con, out_dir)
    return con


def create_view(con, out_dir: str, view: str = "records") -> None:
    """(Re)create the ``records`` view over a dataset directory.

    Hive partitioning is left on (the default when the paths look like
    ``key=value``): DuckDB then reconstructs ``segment_bucket`` and ``camera``
    from the directory names.  Turning it *off* makes DuckDB strip those columns
    from the file schema without re-adding them, which silently loses the
    partition keys.
    """
    glob = dataset_glob(out_dir)
    con.execute(
        f"CREATE OR REPLACE VIEW {view} AS "
        f"SELECT * FROM read_parquet('{glob}', union_by_name=true)"
    )


# ---------------------------------------------------------------------------
# Named analytical queries
# ---------------------------------------------------------------------------
QUERIES: dict[str, dict[str, Any]] = {
    "dataset_totals": {
        "description": "Dataset scale: records, segments, cameras, frames and LiDAR points.",
        "sql": """
            SELECT count(*)                          AS num_records,
                   count(DISTINCT segment_id)        AS num_segments,
                   count(DISTINCT camera)            AS num_cameras,
                   count(DISTINCT (segment_id, frame_index)) AS num_frames,
                   sum(num_objects)                  AS num_objects,
                   sum(num_points_raw)               AS total_lidar_points,
                   sum(num_points_voxel)             AS total_voxel_points,
                   sum(num_points_in_frustum)        AS total_points_in_frustum,
                   avg(num_points_in_frustum)        AS mean_points_in_frustum,
                   avg(num_objects)                  AS mean_objects_per_record
            FROM records
        """,
        "params": {},
    },
    "objects_per_category": {
        "description": "Object histogram by category with mean LiDAR support and range.",
        "sql": """
            SELECT o.category                       AS category,
                   count(*)                         AS num_objects,
                   round(avg(o.num_lidar_points), 2) AS mean_lidar_points,
                   median(o.num_lidar_points)       AS median_lidar_points,
                   round(avg(o.range_m), 2)         AS mean_range_m
            FROM records, unnest(objects) AS t(o)
            GROUP BY 1
            ORDER BY num_objects DESC
        """,
        "params": {},
    },
    "mean_points_by_range_bucket": {
        "description": "Mean LiDAR points per object in the 0-20 / 20-40 / 40+ m bands.",
        "sql": """
            SELECT CASE WHEN o.range_m < 20 THEN '0-20 m'
                        WHEN o.range_m < 40 THEN '20-40 m'
                        ELSE '40+ m' END        AS range_bucket,
                   count(*)                         AS num_objects,
                   round(avg(o.num_lidar_points), 2) AS mean_lidar_points,
                   median(o.num_lidar_points)       AS median_lidar_points,
                   round(avg(o.occlusion_ratio), 4) AS mean_occlusion_ratio
            FROM records, unnest(objects) AS t(o)
            GROUP BY 1
            ORDER BY 1
        """,
        "params": {},
    },
    "visible_fraction": {
        "description": "Fraction of annotated objects that land inside the camera frustum.",
        "sql": """
            SELECT o.category                                        AS category,
                   count(*)                                          AS num_objects,
                   sum(CASE WHEN o.visible THEN 1 ELSE 0 END)         AS num_visible,
                   round(avg(CASE WHEN o.visible THEN 1.0 ELSE 0.0 END), 4) AS visible_fraction
            FROM records, unnest(objects) AS t(o)
            GROUP BY 1
            ORDER BY num_objects DESC
        """,
        "params": {},
    },
    "discrepancy_rate_per_segment": {
        "description": "Per-segment flag rate and score distribution (top 30 by flagged records).",
        "sql": """
            SELECT segment_id,
                   count(*)                                             AS num_records,
                   sum(CASE WHEN discrepancy_flag THEN 1 ELSE 0 END)     AS num_flagged,
                   round(avg(CASE WHEN discrepancy_flag THEN 1.0 ELSE 0.0 END), 4) AS flag_rate,
                   round(avg(discrepancy_score), 4)                      AS mean_score,
                   round(max(discrepancy_score), 4)                      AS max_score
            FROM records
            GROUP BY 1
            ORDER BY num_flagged DESC, segment_id
            LIMIT 30
        """,
        "params": {},
    },
    "hard_frames": {
        "description": "Top-20 hardest frames: very few points in the frustum plus a high discrepancy score.",
        "sql": """
            SELECT segment_id,
                   frame_index,
                   camera,
                   num_points_in_frustum,
                   num_objects,
                   discrepancy_flag,
                   discrepancy_type,
                   round(discrepancy_score, 4) AS discrepancy_score,
                   round(discrepancy_score * 100.0 - num_points_in_frustum, 2) AS difficulty
            FROM records
            ORDER BY difficulty DESC
            LIMIT 20
        """,
        "params": {},
    },
}

#: The parameterised "dataset slice" query.  Every filter is optional; ``NULL``
#: (or ``bare_discrepant_only = FALSE``) disables it.  It uses ``EXISTS`` over the
#: unnested object list so the range band filters whole frames, not object rows.
SLICE_SQL = """
    SELECT segment_id,
           frame_index,
           camera,
           timestamp,
           num_points_raw,
           num_points_in_frustum,
           num_objects,
           num_objects_visible,
           discrepancy_flag,
           discrepancy_type,
           round(discrepancy_score, 4) AS discrepancy_score,
           (SELECT count(*) FROM unnest(objects) AS t(o)
             WHERE o.range_m >= $min_range AND o.range_m <= $max_range) AS num_objects_in_range
    FROM records
    WHERE ($camera IS NULL OR camera = $camera)
      AND num_objects >= $min_objects
      AND (NOT $discrepant_only OR discrepancy_flag)
      AND ($min_range IS NULL OR EXISTS (
              SELECT 1 FROM unnest(objects) AS t(o)
              WHERE o.range_m >= $min_range AND o.range_m <= $max_range))
    ORDER BY discrepancy_score DESC, segment_id, frame_index, camera
"""


def run_query(con, name: str, params: dict[str, Any] | None = None):
    """Execute a named query and return a pandas-free list of dicts."""
    if name not in QUERIES:
        raise KeyError(f"unknown query {name!r}; known: {sorted(QUERIES)}")
    spec = QUERIES[name]
    sql = spec["sql"]
    merged = dict(spec.get("params", {}))
    merged.update(params or {})
    cur = con.execute(sql, merged) if merged else con.execute(sql)
    columns = [d[0] for d in cur.description]
    return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]


def run_all(con) -> dict[str, list[dict[str, Any]]]:
    """Run every non-virtual named query and return ``{name: rows}``."""
    out: dict[str, list[dict[str, Any]]] = {}
    for name, spec in QUERIES.items():
        if spec.get("virtual"):
            continue
        out[name] = run_query(con, name)
    return out


# ---------------------------------------------------------------------------
# Dataset slicing
# ---------------------------------------------------------------------------
def slice_dataset(
    con,
    out_path: str | None = None,
    camera: str | None = None,
    discrepant_only: bool = False,
    min_objects: int = 0,
    min_range: float | None = None,
    max_range: float | None = 200.0,
) -> list[dict[str, Any]]:
    """Run the parameterised slice and (optionally) write it as CSV or JSON.

    Returns the selected frame list so callers can consume it directly; the file
    on disk is a manifest for training/simulation jobs to replay.
    """
    if min_range is not None and max_range is None:
        max_range = 200.0
    params = {
        "camera": camera,
        "min_objects": int(min_objects),
        "discrepant_only": bool(discrepant_only),
        "min_range": None if min_range is None else float(min_range),
        "max_range": None if max_range is None else float(max_range),
    }
    cur = con.execute(SLICE_SQL, params)
    columns = [d[0] for d in cur.description]
    rows = [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        ext = os.path.splitext(out_path)[1].lower()
        if ext == ".json":
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump({"filters": params, "count": len(rows), "frames": rows}, fh, indent=2, default=str)
        else:
            import csv

            with open(out_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def render_markdown(results: dict[str, list[dict[str, Any]]]) -> str:
    """Render the query results as a Markdown document with one table per query."""
    lines = ["# DuckDB query results", ""]
    for name, rows in results.items():
        spec = QUERIES.get(name, {})
        lines.append(f"## `{name}`")
        lines.append("")
        lines.append(spec.get("description", ""))
        lines.append("")
        if not rows:
            lines.append("_no rows_")
            lines.append("")
            continue
        columns = list(rows[0].keys())
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join("---" for _ in columns) + "|")
        for row in rows:
            lines.append("| " + " | ".join(_fmt(row[c]) for c in columns) + " |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def register_cli(sub, add_common) -> None:
    p = sub.add_parser("query", help="run the named DuckDB analytical queries")
    p.add_argument("--in", dest="in_dir", default="data/processed", help="processed Parquet dataset")
    p.add_argument("--all", action="store_true", help="run every named query")
    p.add_argument("--query", dest="query_name", default=None, help="run a single named query")
    p.add_argument("--out", default=None, help="write the Markdown report here")
    p.add_argument("--json-out", default=None, help="write the raw results as JSON here")
    p.add_argument("--threads", type=int, default=None)
    add_common(p)
    p.set_defaults(func=cmd_query)

    s = sub.add_parser("slice", help="export a filtered frame manifest for training/simulation")
    s.add_argument("--in", dest="in_dir", default="data/processed")
    s.add_argument("--camera", default=None, help="restrict to one camera channel")
    s.add_argument("--discrepant-only", action="store_true")
    s.add_argument("--min-objects", type=int, default=0)
    s.add_argument("--min-range", type=float, default=None)
    s.add_argument("--max-range", type=float, default=200.0)
    s.add_argument("--out", default="results/slice.csv")
    s.add_argument("--threads", type=int, default=None)
    add_common(s)
    s.set_defaults(func=cmd_slice)


def cmd_query(args) -> int:
    con = connect(args.in_dir, threads=args.threads)
    if args.query_name:
        results = {args.query_name: run_query(con, args.query_name)}
    else:
        results = run_all(con)
    markdown = render_markdown(results)
    if not args.quiet:
        print(markdown)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(markdown)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)
    return 0


def cmd_slice(args) -> int:
    con = connect(args.in_dir, threads=args.threads)
    rows = slice_dataset(
        con,
        out_path=args.out,
        camera=args.camera,
        discrepant_only=args.discrepant_only,
        min_objects=args.min_objects,
        min_range=args.min_range,
        max_range=args.max_range,
    )
    print(f"selected {len(rows)} frames -> {args.out}")
    if not args.quiet and rows:
        for row in rows[:10]:
            print("  ", json.dumps(row, default=str))
        if len(rows) > 10:
            print(f"   ... {len(rows) - 10} more")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2, default=str)
    return 0
