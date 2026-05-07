#!/usr/bin/env python3
"""Generate hierarchy-aware accuracy visualizations.

Combines Allen Atlas brain region hierarchy with per-class probe accuracy.
Aggregates leaf-level (depth 9) accuracies up through intermediate depths
(8→5) by averaging child accuracies at each level.

Plot versions (NeurIPS-appropriate only):
  V1: Sunburst     — interactive HTML (Plotly), for project page / appendix
  V6: Grouped Bar  — main paper figure, horizontal bars per region grouped by family
  V8: Dot NeurIPS  — supplementary figure, dot per region, Allen family colors

Usage:
    python plot_hierarchy_accuracy.py --results_json /path/to/results.json \
        --atlas_html /path/to/allen_atlas_hierarchy.html \
        --output_dir /path/to/output \
        [--mode linear] [--split test] [--versions all]
"""

import argparse
import json
import os
import pickle
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np

# Single-color heatmap: light (low) → dark (high)
HEATMAP_CMAP = "YlGnBu"  # light yellow → teal → dark blue


# ---------------------------------------------------------------------------
# Recover predictions from eval_progress.pt
# ---------------------------------------------------------------------------

def recover_from_eval_progress(eval_dir, mode="linear"):
    """Extract predictions_*.npz and results.json from eval_progress.pt.

    eval_whisper_region.py saves eval_progress.pt after each mode completes,
    but only writes predictions_*.npz and results.json at the very end.
    If the job is killed mid-eval, the predictions are in eval_progress.pt
    but not as standalone files. This function recovers them.

    Returns True if recovery was successful, False otherwise.
    """
    import torch
    from sklearn.metrics import balanced_accuracy_score

    progress_path = os.path.join(eval_dir, "eval_progress.pt")
    if not os.path.exists(progress_path):
        return False

    progress = torch.load(progress_path, map_location="cpu", weights_only=False)
    all_results = progress.get("all_results", {})
    if not all_results:
        print(f"  eval_progress.pt has no results")
        return False

    completed = progress.get("completed_modes", [])
    print(f"  Recovering from eval_progress.pt: completed modes = {completed}")

    # Get class_names from embeddings cache or radar CSV
    class_names = None
    cache_path = os.path.join(eval_dir, "eval_embeddings_cache.pt")
    if os.path.exists(cache_path):
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        class_names = cache.get("class_names", None)

    if class_names is None:
        # Try radar CSV
        import csv
        for mode_name in all_results:
            radar_csv = os.path.join(eval_dir, f"radar_{mode_name}_test.csv")
            if os.path.exists(radar_csv):
                with open(radar_csv) as f:
                    reader = csv.DictReader(f)
                    class_names = sorted(set(
                        row.get("region", row.get("class", ""))
                        for row in reader
                    ))
                    class_names = [c for c in class_names if c]
                    if class_names:
                        break

    if class_names is None:
        # Last resort: derive from label count
        for res in all_results.values():
            if "test_labels" in res:
                n = int(np.array(res["test_labels"]).max()) + 1
                class_names = [f"class_{i}" for i in range(n)]
                print(f"  WARNING: no class_names found, using placeholders ({n} classes)")
                break
    if class_names is None:
        return False

    n_classes = len(class_names)

    # Save predictions npz for each completed mode
    for mode_name, res in all_results.items():
        save_dict = {}
        for split in ["train", "val", "test"]:
            if f"{split}_preds" in res:
                save_dict[f"{split}_preds"] = np.array(res[f"{split}_preds"])
                save_dict[f"{split}_labels"] = np.array(res[f"{split}_labels"])
        if save_dict:
            out_path = os.path.join(eval_dir, f"predictions_{mode_name}.npz")
            np.savez(out_path, **save_dict)
            print(f"  Saved {out_path} ({len(save_dict)//2} splits)")

    # Build results.json
    summary = {
        "metadata": {
            "num_classes": n_classes,
            "class_names": list(class_names),
        },
        "results": {},
    }

    for mode_name, res in all_results.items():
        mode_summary = {}
        for split in ["train", "val", "test"]:
            if f"{split}_preds" not in res:
                continue
            preds = np.array(res[f"{split}_preds"])
            labels = np.array(res[f"{split}_labels"])
            bal = balanced_accuracy_score(labels, preds)
            mode_summary[f"{split}_bal_acc"] = float(bal)
            mode_summary[f"{split}_n"] = int(len(labels))

            # Per-class recall
            per_class = {}
            for idx, name in enumerate(class_names):
                mask = labels == idx
                if mask.sum() > 0:
                    per_class[name] = float((preds[mask] == idx).mean())
                else:
                    per_class[name] = 0.0
            mode_summary[f"{split}_per_class_acc"] = per_class

        summary["results"][mode_name] = mode_summary

    json_path = os.path.join(eval_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved {json_path} ({list(all_results.keys())})")
    return True


# ---------------------------------------------------------------------------
# Atlas hierarchy helpers
# ---------------------------------------------------------------------------

def load_atlas_from_html(html_path):
    with open(html_path) as f:
        html = f.read()
    m = re.search(r"const ATLAS_DATA\s*=\s*(\{.*?\});", html, re.DOTALL)
    if not m:
        raise ValueError("Could not find ATLAS_DATA in HTML")
    return json.loads(m.group(1))


def build_lookup(node, path=None):
    """Build acronym -> list-of-dicts path from root."""
    if path is None:
        path = []
    entry = {"a": node["a"], "n": node.get("n", ""), "cl": node.get("cl", "#ccc"),
             "d": node.get("d", 0)}
    current = path + [entry]
    result = {node["a"]: current}
    for c in node.get("c", []):
        result.update(build_lookup(c, current))
    return result


def group_classes_by_ancestor(class_names, lookup, depth):
    groups = defaultdict(list)
    for cls in class_names:
        path = lookup.get(cls)
        if path is None:
            groups["Unknown"].append(cls)
            continue
        idx = min(depth, len(path) - 1)
        groups[path[idx]["a"]].append(cls)
    return dict(groups)


# ---------------------------------------------------------------------------
# Build pruned subtree + aggregate accuracies at every node
# ---------------------------------------------------------------------------

def prune_tree(node, keep_set):
    """Prune atlas tree to only paths reaching classes in keep_set."""
    acronym = node["a"]
    children = node.get("c", [])
    pruned_children = []
    for c in children:
        pc = prune_tree(c, keep_set)
        if pc is not None:
            pruned_children.append(pc)
    is_leaf = acronym in keep_set
    if not is_leaf and not pruned_children:
        return None
    out = {
        "a": acronym, "n": node.get("n", ""), "cl": node.get("cl", "#ccc"),
        "d": node.get("d", 0),
    }
    if pruned_children:
        out["c"] = pruned_children
    out["leaf_count"] = sum(c.get("leaf_count", 0) for c in pruned_children) + (1 if is_leaf else 0)
    return out


def aggregate_accuracies(node, per_class_acc):
    """
    LEGACY fallback (no raw predictions available).
    Bottom-up mean of leaf recalls — known to underestimate coarse depths.
    Use propagate_label_accuracies() when raw predictions are available.
    """
    acronym = node["a"]
    children = node.get("c", [])
    is_leaf = acronym in per_class_acc

    if is_leaf and not children:
        node["acc"] = per_class_acc[acronym]
        return [per_class_acc[acronym]]

    all_leaf_accs = []
    if is_leaf:
        all_leaf_accs.append(per_class_acc[acronym])
    for c in children:
        all_leaf_accs.extend(aggregate_accuracies(c, per_class_acc))

    node["acc"] = np.mean(all_leaf_accs) if all_leaf_accs else 0.0
    return all_leaf_accs


def propagate_label_accuracies(pruned_tree, true_labels, pred_labels,
                                class_names, lookup):
    """
    Correct depth-wise accuracy via label propagation (Erdem's approach).

    Instead of averaging leaf recalls upward (which artificially deflates
    coarse-depth accuracy), we remap both true and predicted label arrays
    to each ancestor depth and recompute balanced accuracy directly.

    This guarantees monotonically non-decreasing accuracy as depth decreases
    (coarser classes), because any fine-grained correct prediction is also
    correct at all coarser levels, and fine-grained errors may become correct
    when both pred and true share the same parent.

    Parameters
    ----------
    pruned_tree  : tree dict with aggregated structure
    true_labels  : np.ndarray of int, shape (N,) — leaf-level class indices
    pred_labels  : np.ndarray of int, shape (N,) — leaf-level predicted indices
    class_names  : list of str, index -> acronym
    lookup       : acronym -> list of path dicts from root

    Sets node['acc'] on every node in pruned_tree.
    Also returns per_class_acc dict (leaf recalls) for compatibility.
    """
    from sklearn.metrics import balanced_accuracy_score

    n_classes   = len(class_names)
    id_to_name  = {i: name for i, name in enumerate(class_names)}

    # ── Build ancestor map: (class_idx, target_depth) -> ancestor acronym ─
    # For each leaf class, walk its path and record ancestor at each depth.
    # Classes at shallower depths (e.g. depth 6) map to themselves at deeper
    # depths (7, 8, 9) — they ARE the effective label at those depths.
    ancestor_map = {}  # (class_idx, depth) -> acronym

    # First pass: find global max depth across all classes
    global_max_depth = 0
    for idx, name in id_to_name.items():
        path = lookup.get(name)
        if path:
            global_max_depth = max(global_max_depth,
                                   max(e["d"] for e in path))

    for idx, name in id_to_name.items():
        path = lookup.get(name)
        if path is None:
            continue
        path_by_depth = {entry["d"]: entry["a"] for entry in path}
        depths_in_path = sorted(path_by_depth.keys())
        deepest_ancestor = path_by_depth[max(depths_in_path)]
        # Map to all depths up to global max — at depths beyond the class's
        # own depth, use the class itself as the effective label
        for target_d in range(0, global_max_depth + 1):
            candidates = [d for d in depths_in_path if d <= target_d]
            if candidates:
                use_d = max(candidates)
                ancestor_map[(idx, target_d)] = path_by_depth[use_d]

    # ── Collect all depths present in the pruned tree ─────────────────────
    all_depths = set()
    all_nodes  = {}  # acronym -> node

    def collect(node):
        all_depths.add(node.get("d", 0))
        all_nodes[node["a"]] = node
        for c in node.get("c", []):
            collect(c)

    collect(pruned_tree)

    # ── For each depth: remap arrays -> compute bal_acc per ancestor class ─
    # node_acc[acronym] = balanced accuracy when predicting at that node's depth
    node_acc = {}
    # depth_summary: depth -> {n_classes, bal_acc, per_class: {acronym: recall}}
    depth_summary = {}

    for depth in sorted(all_depths):
        # Remap true and pred to ancestor acronyms at this depth
        true_remapped = np.array([
            ancestor_map.get((t, depth), "__unk__") for t in true_labels
        ])
        pred_remapped = np.array([
            ancestor_map.get((p, depth), "__unk__") for p in pred_labels
        ])

        # Filter out unknowns
        mask = (true_remapped != "__unk__") & (pred_remapped != "__unk__")
        if mask.sum() == 0:
            continue

        tr = true_remapped[mask]
        pr = pred_remapped[mask]

        # Compute per-class recall at this depth
        # Include ALL effective classes: tree nodes at this depth PLUS leaf nodes
        # at shallower depths (they map to themselves at deeper depths).
        # This ensures e.g. depth 9 counts all 105 classes, not just the 6 at depth 9.
        effective_classes = set()
        # 1) Tree nodes exactly at this depth
        for a, nd in all_nodes.items():
            if nd.get("d", 0) == depth:
                effective_classes.add(a)
        # 2) Leaf nodes at shallower depths (they are their own effective label here)
        for a, nd in all_nodes.items():
            if not nd.get("c") and nd.get("d", 0) <= depth:
                effective_classes.add(a)
        # 3) Any class observed in true labels at this depth
        effective_classes |= set(tr)
        all_classes_at_depth = sorted(effective_classes)

        class_recall = {}
        for cls in all_classes_at_depth:
            cls_mask = (tr == cls)
            if cls_mask.sum() == 0:
                # No samples for this class — recall is undefined (0/0).
                # Still record 0 for node_acc but exclude from bal_acc
                # (matches sklearn balanced_accuracy_score behavior).
                class_recall[cls] = None
            else:
                class_recall[cls] = float((pr[cls_mask] == cls).sum()) / cls_mask.sum()

        # Assign to nodes at this depth
        for node_a, node in all_nodes.items():
            if node.get("d", 0) == depth and node_a in class_recall:
                val = class_recall[node_a]
                node_acc[node_a] = val if val is not None else 0.0

        # bal_acc = mean of recalls for classes WITH samples (sklearn convention)
        recalls_with_samples = [v for v in class_recall.values() if v is not None]
        bal_acc = float(np.mean(recalls_with_samples)) if recalls_with_samples else 0.0
        # true_acc = unweighted accuracy: fraction of all samples correct (monotone by design)
        true_acc = float((pr == tr).sum()) / len(tr) if len(tr) > 0 else 0.0
        depth_summary[depth] = {
            "n_classes": len(all_classes_at_depth),
            "bal_acc": bal_acc,
            "true_acc": true_acc,
            "per_class": {k: (v if v is not None else 0.0)
                          for k, v in class_recall.items()},
        }

        print(f"  Depth {depth}: {len(all_classes_at_depth)} classes, "
              f"bal_acc={bal_acc*100:.1f}%  true_acc={true_acc*100:.1f}%")

    # ── Compute per-node SUBTREE accuracy (monotonically increasing) ─────
    # For each node N at depth d_N, compute:
    #   subtree_acc(N) = (# samples in N's subtree correct at d_N) / (# samples in N's subtree)
    # This IS guaranteed monotonic: parent >= child, because any sample
    # correct at child depth is also correct at parent depth.
    #
    # Build map: node_acronym -> set of leaf acronyms in its subtree
    def get_subtree_leaves(node):
        a = node["a"]
        children = node.get("c", [])
        if not children:
            return {a}
        leaves = set()
        for c in children:
            leaves |= get_subtree_leaves(c)
        return leaves

    # Map each leaf acronym to the set of class indices that map to it
    leaf_to_indices = {}
    for idx, name in id_to_name.items():
        leaf_to_indices.setdefault(name, set()).add(idx)

    # For each depth, we already have true_remapped and pred_remapped arrays.
    # Recompute them and store for subtree accuracy calculation.
    depth_arrays = {}
    for depth in sorted(all_depths):
        true_r = np.array([
            ancestor_map.get((t, depth), "__unk__") for t in true_labels
        ])
        pred_r = np.array([
            ancestor_map.get((p, depth), "__unk__") for p in pred_labels
        ])
        mask = (true_r != "__unk__") & (pred_r != "__unk__")
        depth_arrays[depth] = (true_r, pred_r, mask)

    def assign_acc(node):
        a = node["a"]
        d = node.get("d", 0)
        children = node.get("c", [])

        # Recurse first
        for c in children:
            assign_acc(c)

        # Get all leaf acronyms in this node's subtree
        subtree_leaves = get_subtree_leaves(node)

        # Find all sample indices whose true label (at leaf level) is in subtree
        # At depth d, these samples' true labels are remapped to ancestors at d.
        # A sample is "correct at depth d" if true_remapped == pred_remapped.
        if d in depth_arrays:
            true_r, pred_r, valid_mask = depth_arrays[d]
            # Samples whose original true label maps to any leaf in this subtree
            # At depth d, they all map to 'a' (this node's acronym)
            subtree_mask = (true_r == a) & valid_mask
            n_total = subtree_mask.sum()
            if n_total > 0:
                n_correct = ((true_r == pred_r) & subtree_mask).sum()
                node["acc"] = float(n_correct) / float(n_total)
            else:
                node["acc"] = 0.0
        elif a in node_acc:
            node["acc"] = node_acc[a]
        else:
            node["acc"] = 0.0

        return node["acc"]

    assign_acc(pruned_tree)

    # Return per_class_acc at leaf depth for compatibility with other plots
    per_class_acc_propagated = {
        a: node_acc.get(a, 0.0)
        for a, node in all_nodes.items()
        if not node.get("c")  # leaves only
    }
    return per_class_acc_propagated, depth_summary


def get_acc_range(pruned_tree):
    """Get (min, max) accuracy across all nodes."""
    accs = []
    def walk(node):
        accs.append(node.get("acc", 0))
        for c in node.get("c", []):
            walk(c)
    walk(pruned_tree)
    return min(accs), max(accs)


def plot_depth_accuracy(depth_summary, output_path, title="", chance_line=True):
    """
    Plot balanced accuracy vs hierarchy depth — shows label propagation results.

    For each depth, depth-9 predictions are propagated to ancestor labels at
    that depth and balanced accuracy is recomputed. Accuracy monotonically
    increases as depth decreases (fewer, coarser classes).

    Parameters
    ----------
    depth_summary : dict  {depth: {n_classes, bal_acc, per_class: {acronym: recall}}}
    output_path   : str
    title         : str
    chance_line   : bool  draw 1/n_classes chance baseline per depth
    """
    if not depth_summary:
        print("  No depth summary to plot")
        return

    depths = sorted(depth_summary.keys())
    bal_accs = [depth_summary[d]["bal_acc"] * 100 for d in depths]
    true_accs = [depth_summary[d].get("true_acc", depth_summary[d]["bal_acc"]) * 100 for d in depths]
    n_classes = [depth_summary[d]["n_classes"] for d in depths]
    chance = [100.0 / depth_summary[d]["n_classes"] for d in depths]

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Main line: true (unweighted) accuracy — monotone by construction
    color_acc = "#2196F3"
    ax1.plot(depths, true_accs, "o-", color=color_acc, linewidth=2.5,
             markersize=8, zorder=5, label="Accuracy")
    for d, acc, nc in zip(depths, true_accs, n_classes):
        ax1.annotate(f"{acc:.1f}%\n({nc}c)",
                     (d, acc), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontsize=8,
                     color=color_acc, fontweight="bold")

    # Chance baseline
    if chance_line:
        ax1.plot(depths, chance, "s--", color="#F44336", linewidth=1.5,
                 markersize=5, alpha=0.7, zorder=4, label="Chance (1/n_classes)")
        for d, ch, nc in zip(depths, chance, n_classes):
            ax1.annotate(f"{ch:.1f}%", (d, ch),
                         textcoords="offset points", xytext=(0, -14),
                         ha="center", fontsize=7, color="#F44336", alpha=0.8)

    ax1.set_xlabel("Hierarchy depth", fontsize=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.set_xticks(depths)
    ax1.set_xticklabels([f"d{d}" for d in depths])
    ax1.set_ylim(0, max(true_accs) * 1.25)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=10)

    if title:
        ax1.set_title(title, fontsize=13, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved depth accuracy: {output_path}")


# ---------------------------------------------------------------------------
# Depth Top-K Accuracy
# ---------------------------------------------------------------------------

def _build_ancestor_map(class_names, lookup):
    """Build (class_idx, depth) -> ancestor_acronym map."""
    id_to_name = {i: n for i, n in enumerate(class_names)}
    ancestor_map = {}
    global_max_depth = 0
    for idx, name in id_to_name.items():
        path = lookup.get(name)
        if path:
            global_max_depth = max(global_max_depth, max(e["d"] for e in path))
    for idx, name in id_to_name.items():
        path = lookup.get(name)
        if not path:
            continue
        path_by_depth = {e["d"]: e["a"] for e in path}
        depths_in_path = sorted(path_by_depth.keys())
        for target_d in range(0, global_max_depth + 1):
            candidates = [d for d in depths_in_path if d <= target_d]
            if candidates:
                ancestor_map[(idx, target_d)] = path_by_depth[max(candidates)]
    return ancestor_map, global_max_depth


def _remap_logits_to_depth(logits, true_labels, class_names, ancestor_map, depth):
    """Remap leaf-level logits to ancestor logits at given depth.

    Sums raw logits for leaf classes sharing the same ancestor.
    Returns (remapped_logits [N, n_ancestors], remapped_labels [N], ancestor_names).
    Samples with unknown ancestors are filtered out.
    """
    import torch
    n_samples, n_classes = logits.shape

    # Group leaf indices by ancestor at this depth
    ancestor_to_leaves = {}
    for idx in range(min(n_classes, len(class_names))):
        anc = ancestor_map.get((idx, depth))
        if anc:
            ancestor_to_leaves.setdefault(anc, []).append(idx)

    ancestor_names = sorted(ancestor_to_leaves.keys())
    anc_to_idx = {a: i for i, a in enumerate(ancestor_names)}

    # Sum logits for each ancestor group
    remapped = torch.zeros(n_samples, len(ancestor_names), dtype=logits.dtype)
    for anc, leaves in ancestor_to_leaves.items():
        ai = anc_to_idx[anc]
        for li in leaves:
            remapped[:, ai] += logits[:, li]

    # Remap true labels
    new_labels = np.array([
        anc_to_idx.get(ancestor_map.get((int(l), depth), "__unk__"), -1)
        for l in true_labels
    ])
    valid = new_labels >= 0
    return remapped[valid], new_labels[valid], ancestor_names


def plot_depth_topk(depth_summary, logits, true_labels, class_names, lookup,
                    output_path, title="", max_k=10):
    """Top-1 through Top-K propagated accuracy at each hierarchy depth.

    At each depth d, maps both true and top-k predicted leaf labels to their
    ancestor at depth d.  Correct if the true ancestor appears in the top-k
    predicted ancestors.  Shows both balanced accuracy (solid) and unweighted
    accuracy (dashed) for top-1, top-5, top-10.
    """
    import torch

    if not torch.is_tensor(logits):
        logits = torch.tensor(logits, dtype=torch.float32)

    ancestor_map, _ = _build_ancestor_map(class_names, lookup)
    depths = sorted(depth_summary.keys())
    n_classes = logits.shape[1]
    max_k_fetch = min(max_k, n_classes)

    topk_leaf_idx = logits.topk(max_k_fetch, dim=1).indices.cpu().numpy()

    # k -> [acc_at_depth_0, ...]
    topk_acc     = {k: [] for k in range(1, max_k + 1)}
    topk_bal_acc = {k: [] for k in range(1, max_k + 1)}

    for d in depths:
        leaf_to_anc = [ancestor_map.get((idx, d)) for idx in range(n_classes)]
        true_anc = np.array([
            leaf_to_anc[int(l)] if int(l) < n_classes else None
            for l in true_labels
        ])
        valid = np.array([a is not None for a in true_anc])
        if not valid.any():
            for k in range(1, max_k + 1):
                topk_acc[k].append(0.0)
                topk_bal_acc[k].append(0.0)
            continue

        true_anc_v  = true_anc[valid]
        topk_leaf_v = topk_leaf_idx[valid]
        topk_anc = np.array([
            [leaf_to_anc[p] if p < n_classes else None for p in row]
            for row in topk_leaf_v
        ])

        for k in range(1, max_k + 1):
            if k > n_classes:
                topk_acc[k].append(100.0)
                topk_bal_acc[k].append(100.0)
                continue
            k_use = min(k, max_k_fetch)
            correct = np.array([
                true_anc_v[i] in topk_anc[i, :k_use]
                for i in range(len(true_anc_v))
            ])
            topk_acc[k].append(correct.mean() * 100.0)
            unique_cls = np.unique(true_anc_v)
            per_class  = [correct[true_anc_v == cls].mean() for cls in unique_cls]
            topk_bal_acc[k].append(np.mean(per_class) * 100.0)

    # Plot — only top-1, top-5, top-10
    fig, ax = plt.subplots(figsize=(12, 6))
    show_ks = [k for k in [1, 5, 10] if k <= max_k]
    k_styles = {
        1:  {"color": "#1f77b4", "lw": 2.5, "ms": 7, "marker": "o"},
        5:  {"color": "#ff7f0e", "lw": 2.0, "ms": 6, "marker": "s"},
        10: {"color": "#2ca02c", "lw": 2.0, "ms": 6, "marker": "D"},
    }
    for k in show_ks:
        st = k_styles[k]
        m  = st["marker"]
        # Balanced accuracy — solid
        ax.plot(depths, topk_bal_acc[k], f"{m}-", color=st["color"],
                linewidth=st["lw"], markersize=st["ms"],
                label=f"Top-{k} balanced", zorder=10)
        # Unweighted accuracy — dashed
        ax.plot(depths, topk_acc[k], f"{m}--", color=st["color"],
                linewidth=st["lw"] * 0.7, markersize=st["ms"] - 2,
                alpha=0.6, label=f"Top-{k} unweighted", zorder=9)

    # Chance baselines per shown K
    for k in show_ks:
        chance_k = [min(k * 100.0 / depth_summary[d]["n_classes"], 100.0)
                    for d in depths]
        st = k_styles[k]
        ax.plot(depths, chance_k, "x--", color=st["color"], linewidth=1.0,
                markersize=3, alpha=0.4, label=f"Chance top-{k}")

    ax.set_xlabel("Hierarchy depth", fontsize=12)
    ax.set_ylabel("Propagated Accuracy (%)", fontsize=12)
    ax.set_xticks(depths)
    ax.set_xticklabels([f"d{d}\n({depth_summary[d]['n_classes']}c)"
                        for d in depths], fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.18, 1.0),
              borderaxespad=0, framealpha=0.9)
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved depth top-K: {output_path}")


# ---------------------------------------------------------------------------
# Distance-based Top-K Accuracy
# ---------------------------------------------------------------------------

def _load_centroids(centroids_path):
    """Load class centroids from JSON. Returns {acronym: np.array([AP,DV,LR])}."""
    with open(centroids_path) as f:
        raw = json.load(f)
    return {k: np.array(v) for k, v in raw.items()}


def plot_distance_topk(logits, true_labels, class_names, centroids,
                       output_path, title="", max_k=10,
                       distance_thresholds=None):
    """Balanced accuracy as function of distance tolerance, top-1 through top-K.

    For each sample, checks if any of the top-k predicted classes has centroid
    within D micrometers of the true class centroid. Computes balanced accuracy
    (per-class average) at each threshold to handle class imbalance.
    """
    import torch
    if not torch.is_tensor(logits):
        logits = torch.tensor(logits, dtype=torch.float32)

    if distance_thresholds is None:
        distance_thresholds = [0, 100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000]

    n_samples = logits.shape[0]
    n_classes = logits.shape[1]
    max_k = min(max_k, n_classes)
    k_values = list(range(1, max_k + 1))

    # Build centroid array indexed by class ID (sized to max possible label)
    max_id = max(len(class_names), int(true_labels.max()) + 1, n_classes)
    centroid_arr = np.zeros((max_id, 3))
    for i, name in enumerate(class_names):
        if name in centroids:
            centroid_arr[i] = centroids[name]

    # Get top-k predictions for each sample
    topk_indices = logits.topk(max_k, dim=1).indices.numpy()  # [N, max_k]
    true_centroids = centroid_arr[true_labels]  # [N, 3]
    unique_classes = np.unique(true_labels)

    # Precompute distances: [N, max_k] — distance from true centroid to each top-k pred
    pred_dists = np.zeros((n_samples, max_k))
    for j in range(max_k):
        pred_c = centroid_arr[topk_indices[:, j]]
        pred_dists[:, j] = np.linalg.norm(true_centroids - pred_c, axis=1)

    # Compute balanced accuracy for each (k, threshold)
    # bal_acc_matrix[ki][ti] = balanced accuracy
    bal_acc_matrix = np.zeros((max_k, len(distance_thresholds)))
    for ki, k in enumerate(k_values):
        for ti, threshold in enumerate(distance_thresholds):
            within = (pred_dists[:, :k] <= threshold).any(axis=1)
            per_class_acc = []
            for c in unique_classes:
                mask = true_labels == c
                if mask.sum() > 0:
                    per_class_acc.append(within[mask].mean())
            bal_acc_matrix[ki, ti] = np.mean(per_class_acc) * 100 if per_class_acc else 0

    # Plot — distinct colors per K
    fig, ax = plt.subplots(figsize=(12, 6))
    topk_colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f",
    ]
    for ki, k in enumerate(k_values):
        alpha = 1.0 if k <= 5 else 0.7
        lw = 2.5 if k == 1 else 1.8 if k <= 3 else 1.2
        color = topk_colors[ki % len(topk_colors)]
        ls = "-" if k <= 5 else "--"
        ms = 6 if k == 1 else 4 if k <= 5 else 2
        ax.plot(distance_thresholds, bal_acc_matrix[ki], f"o{ls}", color=color,
                linewidth=lw, markersize=ms, alpha=alpha,
                label=f"Top-{k}", zorder=max_k - k + 5)

    # Annotate top-1 first and last
    ax.annotate(f"{bal_acc_matrix[0, 0]:.1f}%",
                (distance_thresholds[0], bal_acc_matrix[0, 0]),
                textcoords="offset points", xytext=(8, 5), fontsize=7,
                color=topk_colors[0], fontweight="bold")
    ax.annotate(f"{bal_acc_matrix[0, -1]:.1f}%",
                (distance_thresholds[-1], bal_acc_matrix[0, -1]),
                textcoords="offset points", xytext=(-15, 8), fontsize=7,
                color=topk_colors[0])

    # Shade between top-1 and top-max
    ax.fill_between(distance_thresholds, bal_acc_matrix[0], bal_acc_matrix[-1],
                    alpha=0.08, color="#2196F3")

    # Reference lines
    ax.axvline(x=250, color="gray", linestyle=":", alpha=0.5, label="250 μm")
    ax.axvline(x=1000, color="gray", linestyle="--", alpha=0.4, label="1000 μm")

    ax.set_xlabel("Distance threshold (μm)", fontsize=12)
    ax.set_ylabel("Balanced accuracy (%)", fontsize=12)
    ax.set_ylim(0, min(bal_acc_matrix.max() * 1.15, 105))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved distance top-K: {output_path}")

    # CSV
    csv_path = output_path.replace(".png", ".csv")
    with open(csv_path, "w") as f:
        f.write("threshold_um," + ",".join(f"top{k}" for k in k_values) + "\n")
        for ti, t in enumerate(distance_thresholds):
            vals = [f"{bal_acc_matrix[ki, ti]:.2f}" for ki in range(max_k)]
            f.write(f"{t}," + ",".join(vals) + "\n")


# ---------------------------------------------------------------------------
# Distance vs Error Scatter
# ---------------------------------------------------------------------------

def plot_distance_error(logits, true_labels, class_names, centroids, lookup,
                        output_path, title="", max_samples=10000):
    """Distance error analysis: scatter, per-class colors, binned balanced accuracy.

    Panel A (top-left):  correct vs incorrect scatter.
    Panel B (top-right): per leaf class, Allen atlas colors.
    Panel C (bottom-left): balanced accuracy per distance bin.
    Panel D (bottom-right): summary stats.
    """
    import torch
    import colorsys
    if not torch.is_tensor(logits):
        logits = torch.tensor(logits, dtype=torch.float32)

    probs = torch.softmax(logits.float(), dim=1)
    confidence = probs.max(dim=1).values.numpy()
    pred_labels = logits.argmax(dim=1).numpy()
    correct = (pred_labels == true_labels)

    # Centroid array (sized to max possible label)
    max_id = max(len(class_names), int(true_labels.max()) + 1, logits.shape[1])
    centroid_arr = np.zeros((max_id, 3))
    for i, name in enumerate(class_names):
        if name in centroids:
            centroid_arr[i] = centroids[name]

    # Error distances
    true_c = centroid_arr[true_labels]
    pred_c = centroid_arr[pred_labels]
    error_dist = np.linalg.norm(true_c - pred_c, axis=1)

    # Subsample for scatter plots if needed
    n = len(error_dist)
    if n > max_samples:
        idx = np.random.RandomState(42).choice(n, max_samples, replace=False)
        error_dist_s = error_dist[idx]
        confidence_s = confidence[idx]
        correct_s = correct[idx]
        true_labels_s = true_labels[idx]
    else:
        error_dist_s = error_dist
        confidence_s = confidence
        correct_s = correct
        true_labels_s = true_labels

    max_dist = error_dist.max() if len(error_dist) > 0 else 4000.0

    fig, axes = plt.subplots(2, 2, figsize=(18, 14),
                              gridspec_kw={"height_ratios": [3, 2]})

    # ── Panel A: correct vs incorrect ──
    ax = axes[0, 0]
    ax.scatter(error_dist_s[~correct_s], confidence_s[~correct_s],
               c="#EF5350", alpha=0.15, s=8,
               label=f"Incorrect ({(~correct_s).sum()})", zorder=2)
    ax.scatter(error_dist_s[correct_s], confidence_s[correct_s],
               c="#66BB6A", alpha=0.3, s=12,
               label=f"Correct ({correct_s.sum()})", zorder=3)
    ax.set_xlabel("Error distance (μm)")
    ax.set_ylabel("Confidence (max softmax)")
    ax.set_title("Correct vs Incorrect")
    ax.legend(fontsize=9)
    ax.set_xlim(-50, max_dist * 1.05)
    ax.grid(alpha=0.2)

    # ── Panel B: per leaf class, Allen atlas colors ──
    ax2 = axes[0, 1]

    # Get Allen color per class, boost saturation
    class_colors = {}
    for ci, cname in enumerate(class_names):
        path = lookup.get(cname)
        if path:
            hex_color = path[-1].get("cl", "CCCCCC")
            r, g, b = _hex_to_rgb01(hex_color)
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            s = min(1.0, s * 1.5 + 0.2)
            v = min(1.0, max(0.45, v * 0.85))
            class_colors[ci] = colorsys.hsv_to_rgb(h, s, v)
        else:
            class_colors[ci] = (0.5, 0.5, 0.5)

    # Plot each class
    unique_classes = np.unique(true_labels_s)
    for ci in unique_classes:
        mask = true_labels_s == ci
        if mask.sum() == 0:
            continue
        color = class_colors.get(int(ci), (0.5, 0.5, 0.5))
        ax2.scatter(error_dist_s[mask], confidence_s[mask],
                    c=[color], alpha=0.4, s=8, zorder=2)

    # Legend: show depth-5 ancestor groups as summary
    groups = group_classes_by_ancestor(class_names, lookup, 5)
    group_handles = []
    for gname in sorted(groups.keys()):
        path = lookup.get(gname)
        if path:
            hex_color = path[-1].get("cl", "CCCCCC")
            r, g, b = _hex_to_rgb01(hex_color)
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            s = min(1.0, s * 1.5 + 0.2)
            v = min(1.0, max(0.45, v * 0.85))
            gc = colorsys.hsv_to_rgb(h, s, v)
        else:
            gc = (0.5, 0.5, 0.5)
        group_handles.append(
            mpatches.Patch(color=gc, label=f"{gname} ({len(groups[gname])}c)"))
    ax2.legend(handles=group_handles, fontsize=6, ncol=2, loc="upper right",
               markerscale=2, framealpha=0.9)

    ax2.set_xlabel("Error distance (μm)")
    ax2.set_ylabel("Confidence (max softmax)")
    ax2.set_title(f"By class ({len(class_names)} classes, Allen colors)")
    ax2.set_xlim(-50, max_dist * 1.05)
    ax2.grid(alpha=0.2)

    # ── Panel C: balanced accuracy per distance bin ──
    ax3 = axes[1, 0]
    dist_bins = [(0, 0, "0 (exact)"),
                 (0, 500, "0–500"),
                 (500, 1000, "500–1000"),
                 (1000, 1500, "1000–1500"),
                 (1500, 2000, "1500–2000"),
                 (2000, 3000, "2000–3000"),
                 (3000, max_dist + 1, f"3000+")]

    bin_labels = []
    bin_bal_accs = []
    bin_counts = []
    for lo, hi, label in dist_bins:
        if lo == 0 and hi == 0:
            # Exact match = correct predictions
            per_class_acc = []
            for c in np.unique(true_labels):
                cmask = true_labels == c
                if cmask.sum() > 0:
                    per_class_acc.append(correct[cmask].mean())
            bal = np.mean(per_class_acc) * 100 if per_class_acc else 0
            cnt = correct.sum()
        else:
            # "Within bin" = error distance in [lo, hi)
            within = (error_dist <= hi) if lo == 0 else ((error_dist > lo) & (error_dist <= hi))
            # For bal_acc: fraction of each class's samples that fall within this bin
            # Actually: we want bal_acc if "correct" means "error_dist <= hi"
            # Redefine: at threshold hi, a sample is "correct" if error_dist <= hi
            within_thresh = error_dist <= hi
            per_class_acc = []
            for c in np.unique(true_labels):
                cmask = true_labels == c
                if cmask.sum() > 0:
                    per_class_acc.append(within_thresh[cmask].mean())
            bal = np.mean(per_class_acc) * 100 if per_class_acc else 0
            cnt = within_thresh.sum()

        bin_labels.append(label)
        bin_bal_accs.append(bal)
        bin_counts.append(cnt)

    # Bar chart
    x_pos = np.arange(len(bin_labels))
    bars = ax3.bar(x_pos, bin_bal_accs, color="#42A5F5", edgecolor="#1565C0",
                   linewidth=0.8, alpha=0.85)
    # Annotate each bar
    for i, (b, acc, cnt) in enumerate(zip(bars, bin_bal_accs, bin_counts)):
        ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5,
                 f"{acc:.1f}%\n({cnt})",
                 ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bin_labels, fontsize=9)
    ax3.set_xlabel("Distance threshold (μm)")
    ax3.set_ylabel("Balanced accuracy (%)")
    ax3.set_title("Cumulative balanced accuracy at distance thresholds")
    ax3.set_ylim(0, min(max(bin_bal_accs) * 1.3, 105))
    ax3.grid(axis="y", alpha=0.3)

    # ── Panel D: summary stats ──
    ax4 = axes[1, 1]
    ax4.axis("off")
    med_c = f"{np.median(error_dist[correct]):.0f}" if correct.sum() > 0 else "N/A"
    mean_c = f"{error_dist[correct].mean():.0f}" if correct.sum() > 0 else "N/A"
    med_i = f"{np.median(error_dist[~correct]):.0f}" if (~correct).sum() > 0 else "N/A"
    mean_i = f"{error_dist[~correct].mean():.0f}" if (~correct).sum() > 0 else "N/A"
    stats_text = (
        f"Total samples: {n}\n"
        f"Classes: {len(class_names)}\n"
        f"Top-1 bal_acc: {bin_bal_accs[0]:.2f}%\n"
        f"Mean confidence: {confidence.mean():.4f}\n\n"
        f"Error distance (μm):\n"
        f"  Overall:   median={np.median(error_dist):.0f}, "
        f"mean={error_dist.mean():.0f}, max={max_dist:.0f}\n"
        f"  Correct:   median={med_c}, mean={mean_c}\n"
        f"  Incorrect: median={med_i}, mean={mean_i}\n\n"
        f"Cumulative bal_acc:\n"
        f"  ≤500μm:  {bin_bal_accs[1]:.1f}%\n"
        f"  ≤1000μm: {bin_bal_accs[2]:.1f}%\n"
        f"  ≤2000μm: {bin_bal_accs[4]:.1f}%\n"
        f"  ≤3000μm: {bin_bal_accs[5]:.1f}%"
    )
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
             fontsize=10, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5", alpha=0.8))

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved distance error scatter: {output_path}")


# ---------------------------------------------------------------------------
# V1 — Plotly Sunburst (interactive HTML) with heatmap
# ---------------------------------------------------------------------------

def plot_sunburst_plotly(pruned_tree, per_class_acc, output_path, title=""):
    try:
        import plotly.graph_objects as go
        import plotly.express as px
    except ImportError:
        print("WARNING: plotly not installed, skipping sunburst")
        return

    vmin, vmax = get_acc_range(pruned_tree)

    ids, labels, parents, values, colors, hover, custom = [], [], [], [], [], [], []

    def walk(node, parent_id=""):
        nid = node["a"]
        acc = node.get("acc", 0)
        children = node.get("c", [])
        is_leaf = nid in per_class_acc
        n_leaves = node.get("leaf_count", 1)

        ids.append(nid)
        labels.append(nid)
        parents.append(parent_id)
        values.append(1 if is_leaf else node.get("leaf_count", 1))
        custom.append(acc * 100)

        if nid == "root" or nid == "grey":
            hover.append(f"<b>{nid}</b>: {node['n']}<br>{n_leaves} regions")
        elif is_leaf:
            hover.append(f"<b>{nid}</b>: {node['n']}<br>Acc: {acc*100:.1f}%")
        else:
            hover.append(f"<b>{nid}</b>: {node['n']}<br>Mean acc: {acc*100:.1f}% ({n_leaves} regions)")

        for c in sorted(children, key=lambda c: c.get("a", "")):
            walk(c, nid)

    walk(pruned_tree)

    fig = go.Figure(go.Sunburst(
        ids=ids,
        labels=labels,
        parents=parents,
        values=values,
        marker=dict(
            colors=custom,
            colorscale="YlGnBu",
            cmin=0,
            cmax=max(max(custom), 1),
            colorbar=dict(title="Acc (%)", thickness=15),
            line=dict(width=0.5, color="#fff"),
        ),
        hovertext=hover,
        hoverinfo="text",
        branchvalues="total",
        maxdepth=5,
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        margin=dict(t=60, l=10, r=10, b=10),
        width=950, height=950,
    )
    fig.write_html(output_path)
    print(f"  Saved sunburst: {output_path}")


# ---------------------------------------------------------------------------
# Static Sunburst (matplotlib)
# ---------------------------------------------------------------------------

def plot_sunburst_static(pruned_tree, per_class_acc, output_path, title="",
                         depth_summary=None, max_depth=None, horizontal_labels=False,
                         outer_label_fontsize=5.0, outer_label_elevation=0.4):
    """
    Static matplotlib sunburst with Allen Atlas region colors.
    Light/desaturated = low accuracy, dark/saturated = high accuracy.
    Each ring = one depth level. Wedge width proportional to leaf count.
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.patches import Wedge
    import colorsys

    def acc_modulate(hex_color, acc):
        """Modulate Allen color by accuracy: low acc = light/washed, high = full color."""
        r, g, b = _hex_to_rgb01(hex_color)
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        # acc in [0, 1]. At acc=0: very light (s→0.05, v→0.95).
        # At acc=1: full saturation and value.
        t = max(0.0, min(1.0, acc))
        s_out = 0.05 + t * (s - 0.05)
        v_out = 0.95 + t * (v - 0.95)
        r2, g2, b2 = colorsys.hsv_to_rgb(h, s_out, v_out)
        return (r2, g2, b2)

    # ── Tree traversal helpers ───────────────────────────────────────────
    def tree_max_depth(node):
        d = node.get("d", 0)
        for c in node.get("c", []):
            d = max(d, tree_max_depth(c))
        return d

    tree_md = tree_max_depth(pruned_tree)
    if max_depth is None:
        max_depth = tree_md

    def count_leaves(node):
        children = node.get("c", [])
        if not children:
            node["_lc"] = 1
            return 1
        total = sum(count_leaves(c) for c in children)
        node["_lc"] = total
        return total

    total_leaves = count_leaves(pruned_tree)

    # ── Build wedge list with Allen colors ────────────────────────────────
    wedges = []

    def layout(node, theta_start, theta_end):
        d = node.get("d", 0)
        a = node["a"]
        n = node.get("n", a)
        acc = node.get("acc", 0)
        cl = node.get("cl", "#CCCCCC")
        lc = node.get("_lc", 1)
        children = node.get("c", [])

        if d <= max_depth:
            wedges.append({
                "d": d, "t0": theta_start, "t1": theta_end,
                "acc": acc, "a": a, "n": n, "lc": lc, "cl": cl,
                "is_leaf": not children or d == max_depth,
            })

        if children and d < max_depth:
            # Use stable atlas order (alphabetical by acronym) so layout is
            # identical across models regardless of per-model accuracy values.
            sorted_children = sorted(children, key=lambda c: c.get("a", ""))
            span = theta_end - theta_start
            offset = theta_start
            for c in sorted_children:
                c_lc = c.get("_lc", 1)
                c_span = span * c_lc / lc
                layout(c, offset, offset + c_span)
                offset += c_span

    layout(pruned_tree, 0, 360)

    # ── Draw ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(20, 20), subplot_kw={"aspect": "equal"})

    ring_width = 0.85
    inner_r = 1.0

    for w in wedges:
        d = w["d"]
        r_inner = inner_r + d * ring_width
        r_outer = r_inner + ring_width * 0.92

        theta1 = w["t0"]
        theta2 = w["t1"]
        if theta2 - theta1 < 0.3:
            continue

        # Allen color modulated by accuracy
        try:
            color = acc_modulate(w["cl"], w["acc"])
        except Exception:
            color = (0.85, 0.85, 0.85)

        wedge = Wedge(
            center=(0, 0), r=r_outer, theta1=theta1, theta2=theta2,
            width=r_outer - r_inner,
            facecolor=color, edgecolor="white", linewidth=0.5,
            zorder=2,
        )
        ax.add_patch(wedge)

        # ── Inner labels (for wedges with enough space) ────────────────
        angle_span = theta2 - theta1
        mid_angle = (theta1 + theta2) / 2
        mid_r = (r_inner + r_outer) / 2
        rad = np.radians(mid_angle)
        tx = mid_r * np.cos(rad)
        ty = mid_r * np.sin(rad)

        text_angle = mid_angle
        if 90 < mid_angle < 270:
            text_angle += 180

        acc_pct = w["acc"] * 100
        if horizontal_labels:
            min_angle_for_label = 10.0 if d <= 5 else 14.0 if d <= 7 else 20.0
        else:
            min_angle_for_label = 3.0 if d <= 5 else 4.0 if d <= 7 else 6.0
        if angle_span >= min_angle_for_label and d > 0:
            if horizontal_labels:
                fontsize = 9 if d <= 5 else 7.5 if d <= 7 else 6.0
            else:
                fontsize = 7 if d <= 5 else 5.5 if d <= 7 else 4.5
            label = f"{w['a']}\n{acc_pct:.0f}%"
            lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            txt_color = "white" if lum < 0.5 else "#222222"
            inner_rot = 0 if horizontal_labels else text_angle - 90
            ax.text(tx, ty, label, ha="center", va="center",
                    fontsize=fontsize, fontweight="bold",
                    rotation=inner_rot, rotation_mode="anchor",
                    color=txt_color, alpha=0.9, zorder=3)

    # ── Outer labels for ALL leaf wedges ─────────────────────────────
    outer_r = inner_r + (max_depth + 1) * ring_width
    label_r = outer_r + outer_label_elevation

    # Collect leaf labels with angles, then de-overlap
    leaf_labels = []
    for w in wedges:
        if not w["is_leaf"]:
            continue
        theta1 = w["t0"]
        theta2 = w["t1"]
        if theta2 - theta1 < 0.15:
            continue
        mid_angle = (theta1 + theta2) / 2
        leaf_labels.append((mid_angle, w))

    # Sort by angle, then push apart labels that are too close
    leaf_labels.sort(key=lambda x: x[0])
    min_sep = 360.0 / max(len(leaf_labels), 1) * 0.7  # minimum angular separation
    min_sep = max(min_sep, 8.0 if horizontal_labels else 2.0)
    adjusted_angles = [a for a, _ in leaf_labels]
    # Simple greedy de-overlap pass
    for i in range(1, len(adjusted_angles)):
        if adjusted_angles[i] - adjusted_angles[i-1] < min_sep:
            adjusted_angles[i] = adjusted_angles[i-1] + min_sep

    for i, (orig_angle, w) in enumerate(leaf_labels):
        angle = adjusted_angles[i]
        acc_pct = w["acc"] * 100
        rad_orig = np.radians(orig_angle)
        rad_adj = np.radians(angle)

        # Thin line from wedge outer edge to label
        lx1 = (outer_r - 0.05) * np.cos(rad_orig)
        ly1 = (outer_r - 0.05) * np.sin(rad_orig)
        lx2 = (label_r + 0.05) * np.cos(rad_adj)
        ly2 = (label_r + 0.05) * np.sin(rad_adj)
        ax.plot([lx1, lx2], [ly1, ly2], color="#bbb", linewidth=0.3,
                zorder=1, alpha=0.5)

        # Label text — use dark version of Allen color for readability
        tx = (label_r + 0.15) * np.cos(rad_adj)
        ty = (label_r + 0.15) * np.sin(rad_adj)

        text_angle = angle
        ha = "left"
        if 90 < angle < 270:
            text_angle += 180
            ha = "right"

        # Dark Allen color (full saturation, reduced value for contrast)
        try:
            r, g, b = _hex_to_rgb01(w["cl"])
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            # Darken: keep hue, boost saturation, reduce value
            r2, g2, b2 = colorsys.hsv_to_rgb(h, min(1.0, s * 1.3 + 0.2), v * 0.55)
            label_color = (r2, g2, b2)
        except Exception:
            label_color = (0.3, 0.3, 0.3)

        outer_rot = 0 if horizontal_labels else text_angle
        outer_fs = 7.0 if horizontal_labels else outer_label_fontsize
        ax.text(tx, ty, f"{w['a']} {acc_pct:.0f}%",
                ha=ha, va="center", fontsize=outer_fs, fontweight="bold",
                rotation=outer_rot, rotation_mode="anchor",
                color=label_color, alpha=0.95, zorder=3)

    # Center label
    root_acc = pruned_tree.get("acc", 0) * 100
    ax.text(0, 0, f"root\n{root_acc:.0f}%", ha="center", va="center",
            fontsize=12, fontweight="bold", zorder=5)

    # Depth ring labels at top
    for d in range(0, min(max_depth + 1, tree_md + 1)):
        r = inner_r + d * ring_width + ring_width * 0.46
        ax.text(0, r + 0.15, f"d{d}", ha="center", va="bottom",
                fontsize=7, color="#555", fontstyle="italic", zorder=4)

    # Legend text
    legend_y = -(label_r + 4.0)
    ax.text(0, legend_y, "Light = low accuracy   |   Dark/saturated = high accuracy",
            ha="center", va="top", fontsize=11, color="#555", fontstyle="italic")

    # Limits — extra space for outer labels
    max_r = label_r + 5.0
    ax.set_xlim(-max_r, max_r)
    ax.set_ylim(legend_y - 0.5, max_r)
    ax.set_axis_off()

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"  Saved static sunburst: {output_path}")


# ---------------------------------------------------------------------------
# V6 — Horizontal Bar Chart with Allen Atlas Colors
# ---------------------------------------------------------------------------

def plot_grouped_bar(per_class_acc, class_names, lookup, output_path,
                     title="", sample_counts=None):
    """Simple horizontal bar chart: one bar per class, sorted by recall,
    colored with Allen atlas region colors."""
    import colorsys

    # Sort classes by accuracy descending
    sorted_classes = sorted(class_names, key=lambda c: -per_class_acc.get(c, 0))

    n = len(sorted_classes)
    fig_height = max(12, n * 0.18 + 2)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    max_acc = max(per_class_acc.values()) * 100 if per_class_acc else 1

    y_positions = np.arange(n)[::-1]  # top = highest acc

    for i, cls in enumerate(sorted_classes):
        y = y_positions[i]
        acc = per_class_acc.get(cls, 0)

        # Get Allen atlas color from lookup (lookup[cls] is a list of dicts, last = leaf)
        hex_color = "#888888"
        if cls in lookup and lookup[cls]:
            hex_color = lookup[cls][-1].get("cl", "#888888")
        try:
            r, g, b = _hex_to_rgb01(hex_color)
        except Exception:
            r, g, b = 0.5, 0.5, 0.5

        # Slightly darken for bar visibility
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        r2, g2, b2 = colorsys.hsv_to_rgb(h, min(1.0, s * 1.2 + 0.1), v * 0.85)
        bar_color = (r2, g2, b2)

        ax.barh(y, acc * 100, height=0.7, color=bar_color,
                edgecolor="white", linewidth=0.3)

        # Class name on left
        ax.text(-0.5, y, cls, ha="right", va="center", fontsize=5.5,
                color="#333", family="monospace")

        # Accuracy on right of bar
        if acc > 0:
            ax.text(acc * 100 + 0.3, y, f"{acc*100:.1f}%", ha="left",
                    va="center", fontsize=5, color="#555")

        # Sample count
        if sample_counts:
            sc = sample_counts.get(cls, 0)
            if sc > 0:
                ax.text(max_acc + 5, y, f"n={sc}", ha="left", va="center",
                        fontsize=4.5, color="#999", family="monospace")

    # Random baseline
    random_acc = 100 / max(len(class_names), 1)
    ax.axvline(random_acc, color="red", linestyle="--", alpha=0.5, linewidth=1,
               label=f"Random ({random_acc:.1f}%)")

    ax.set_xlim(-0.5, max_acc + 12)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_yticks([])
    ax.set_xlabel("Recall (%)", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved bar chart: {output_path}")


# ---------------------------------------------------------------------------
# V8 — NeurIPS Dot Plot: Allen colors per family, size=n, x=recall
# ---------------------------------------------------------------------------

def _hex_to_rgb01(hex_color):
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return r / 255, g / 255, b / 255


def _lighten(hex_color, amount=0.82):
    """Lighten a hex color for background bands."""
    r, g, b = _hex_to_rgb01(hex_color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def plot_dot_neurips(pruned_tree, per_class_acc, output_path, title="",
                     sample_counts=None, min_depth=4, collapse_zeros=True):
    """
    NeurIPS-quality dot hierarchy plot.

    Layout
    ------
    Left  panel : indented region labels with depth tick marks
    Right panel : dot at recall (%), color = Allen family color,
                  size = sample count, background band = family

    Changes vs V7
    -------------
    - Color encodes top-level Allen family (categorical), NOT accuracy
    - Accuracy is ONLY encoded by x-position (cleaner single channel)
    - Size encodes sample count
    - Background bands per family using lightened Allen color
    - Larger row height & fonts (NeurIPS readable at 6.75" column width)
    - Zero-recall leaves optionally collapsed into per-group annotation
    - Depth indentation uses actual Allen depth, marked on left margin
    """

    # ── 1. Flatten tree into rows ──────────────────────────────────────────
    rows = []

    def walk(node, top_color="#cccccc", top_acronym=""):
        d = node.get("d", 0)
        children = node.get("c", [])
        is_leaf = node["a"] in per_class_acc
        acc = node.get("acc", 0)

        # Determine top-level family color (depth==5 nodes in the pruned tree)
        if d == min_depth:
            top_color = node.get("cl", "#cccccc")
            top_acronym = node["a"]

        if d >= min_depth:
            rows.append({
                "depth": d,
                "acronym": node["a"],
                "name": node.get("n", ""),
                "acc": acc,
                "is_leaf": is_leaf,
                "n_leaves": node.get("leaf_count", 1),
                "top_color": top_color,
                "top_acronym": top_acronym,
            })

        for c in sorted(children, key=lambda x: -x.get("acc", 0)):
            walk(c, top_color, top_acronym)

    walk(pruned_tree)

    if not rows:
        print("  No rows to plot — check min_depth setting")
        return

    # ── 2. Optionally collapse zero-recall leaves ──────────────────────────
    if collapse_zeros:
        collapsed = []
        zero_buffer = []
        zero_parent = None

        def flush_zeros():
            if zero_buffer:
                parent = zero_buffer[0]["top_acronym"]
                collapsed.append({
                    "depth": zero_buffer[0]["depth"],
                    "acronym": f"  ({len(zero_buffer)} regions, 0% recall)",
                    "name": "",
                    "acc": 0,
                    "is_leaf": False,
                    "n_leaves": len(zero_buffer),
                    "top_color": zero_buffer[0]["top_color"],
                    "top_acronym": zero_buffer[0]["top_acronym"],
                    "is_zero_summary": True,
                })
                zero_buffer.clear()

        for row in rows:
            if row.get("is_leaf") and row["acc"] == 0:
                if zero_buffer and zero_buffer[0]["top_acronym"] != row["top_acronym"]:
                    flush_zeros()
                zero_buffer.append(row)
            else:
                flush_zeros()
                collapsed.append(row)
        flush_zeros()
        rows = collapsed

    n = len(rows)

    # ── 3. Figure layout ───────────────────────────────────────────────────
    row_h = 0.38                              # inches per row — bigger than V7
    fig_height = max(10, n * row_h + 2.5)
    fig_height = min(fig_height, 60)          # cap for very long figures

    fig, (ax_labels, ax_dots) = plt.subplots(
        1, 2, figsize=(14, fig_height),
        gridspec_kw={"width_ratios": [1.0, 2.2], "wspace": 0.01},
        sharey=True,
    )

    max_acc_val = max((r["acc"] for r in rows), default=0.01)
    x_max = max(max_acc_val * 100 + 8, 15)

    # ── 4. Sample count scaling ────────────────────────────────────────────
    if sample_counts:
        leaf_counts = [sample_counts.get(r["acronym"], 0)
                       for r in rows if r.get("is_leaf")]
        max_sc = max(leaf_counts) if leaf_counts else 1
        min_sc = min((s for s in leaf_counts if s > 0), default=0)
    else:
        max_sc, min_sc = 1, 0

    def scale_size(sc):
        if max_sc <= min_sc or sc == 0:
            return 30
        return 25 + (sc - min_sc) / (max_sc - min_sc) * 180

    # ── 5. Collect unique top-level families for background bands ──────────
    y_positions = np.arange(n)[::-1].astype(float)
    min_depth_val = min(r["depth"] for r in rows)

    # Build band spans per top-level family
    family_spans = {}  # top_acronym -> (y_min, y_max, color)
    for i, row in enumerate(rows):
        ta = row["top_acronym"]
        y = y_positions[i]
        if ta not in family_spans:
            family_spans[ta] = [y, y, row["top_color"]]
        else:
            family_spans[ta][0] = min(family_spans[ta][0], y)
            family_spans[ta][1] = max(family_spans[ta][1], y)

    # Draw background bands
    for ta, (ylo, yhi, cl) in family_spans.items():
        bg = _lighten(cl, amount=0.88)
        for ax in (ax_labels, ax_dots):
            ax.axhspan(ylo - 0.5, yhi + 0.5, color=bg, zorder=0, linewidth=0)

    # ── 6. Draw rows ───────────────────────────────────────────────────────
    random_acc = 100 / len(per_class_acc) if per_class_acc else 1

    for i, row in enumerate(rows):
        y = y_positions[i]
        indent_level = row["depth"] - min_depth_val
        indent_str = "  " * indent_level
        acc_pct = row["acc"] * 100
        fc = row["top_color"]          # face color = Allen family color
        try:
            rgb = _hex_to_rgb01(fc)
        except Exception:
            rgb = (0.6, 0.6, 0.6)

        is_zero_summary = row.get("is_zero_summary", False)

        if is_zero_summary:
            # Collapsed zero row — italic annotation, no dot
            ax_labels.text(0.98, y, f"{indent_str}{row['acronym']}",
                           ha="right", va="center", fontsize=6.5,
                           color="#aaa", style="italic",
                           transform=ax_labels.get_yaxis_transform())
            continue

        if row["is_leaf"]:
            # ── Leaf node ─────────────────────────────────────────────────
            sc = sample_counts.get(row["acronym"], 0) if sample_counts else 0
            dot_size = scale_size(sc)

            ax_dots.scatter(acc_pct, y, s=dot_size,
                            color=rgb, edgecolors="#444",
                            linewidth=0.5, zorder=4)

            # Guide line from 0 to dot, colored faintly by family
            ax_dots.plot([0, acc_pct], [y, y], '-',
                         color=(*rgb, 0.25), linewidth=0.6, zorder=1)

            # Label
            sc_str = f" n={sc}" if sc > 0 else ""
            label_text = f"{indent_str}{row['acronym']}{sc_str}"
            ax_labels.text(0.98, y, label_text,
                           ha="right", va="center", fontsize=7,
                           color="#333", family="monospace",
                           transform=ax_labels.get_yaxis_transform())

            # Acc annotation next to dot
            if acc_pct >= 1.0:
                ax_dots.text(acc_pct + 0.6, y, f"{acc_pct:.1f}%",
                             ha="left", va="center", fontsize=6.5, color="#555")

        else:
            # ── Internal (parent) node ────────────────────────────────────
            ax_dots.scatter(acc_pct, y, s=90, color=rgb,
                            marker="D", edgecolors="#222",
                            linewidth=0.8, zorder=5)

            ax_dots.plot([0, acc_pct], [y, y], '-',
                         color=(*rgb, 0.4), linewidth=1.0, zorder=1)

            label_text = f"{indent_str}{row['acronym']}  ({row['n_leaves']} regions)"
            ax_labels.text(0.98, y, label_text,
                           ha="right", va="center", fontsize=8,
                           fontweight="bold", color="#111",
                           family="monospace",
                           transform=ax_labels.get_yaxis_transform())

            ax_dots.text(acc_pct + 0.6, y, f"{acc_pct:.1f}%",
                         ha="left", va="center", fontsize=7.5,
                         fontweight="bold", color="#222")

            # Separator line above each top-level family header
            if row["depth"] == min_depth_val:
                ax_dots.axhline(y + 0.5, color="#bbb", linewidth=0.6,
                                linestyle="-", zorder=2)
                ax_labels.axhline(y + 0.5, color="#bbb", linewidth=0.6,
                                  linestyle="-", zorder=2)

    # ── 7. Random baseline ─────────────────────────────────────────────────
    ax_dots.axvline(random_acc, color="#e74c3c", linestyle="--",
                    alpha=0.6, linewidth=1.2,
                    label=f"Chance ({random_acc:.1f}%)")

    # ── 8. Depth guide on left margin ─────────────────────────────────────
    # Show depth tick marks as small labels at the top of ax_labels
    depth_vals = sorted(set(r["depth"] for r in rows if not r.get("is_zero_summary")))
    for dv in depth_vals:
        indent_level = dv - min_depth_val
        x_pos = 1.0 - (len("  " * indent_level) / 40.0)  # rough mapping
        ax_labels.text(x_pos, n + 0.3, f"d{dv}",
                       ha="center", va="bottom", fontsize=6,
                       color="#aaa", transform=ax_labels.get_yaxis_transform())

    # ── 9. Axes styling ────────────────────────────────────────────────────
    ax_dots.set_xlim(-1, x_max)
    ax_dots.set_ylim(-1, n)
    ax_dots.set_xlabel("Recall (%)", fontsize=11)
    ax_dots.spines["top"].set_visible(False)
    ax_dots.spines["right"].set_visible(False)
    ax_dots.spines["left"].set_visible(False)
    ax_dots.set_yticks([])
    ax_dots.tick_params(axis="x", labelsize=9)
    ax_dots.grid(axis="x", color="#eee", linewidth=0.5, zorder=0)

    ax_labels.set_xlim(0, 1)
    ax_labels.axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.001)

    # ── 10. Legend: dot size = sample count ───────────────────────────────
    if sample_counts and max_sc > min_sc:
        legend_ns = [min_sc, (min_sc + max_sc) // 2, max_sc]
        legend_handles = [
            ax_dots.scatter([], [], s=scale_size(ns),
                            color="#aaa", edgecolors="#555",
                            linewidth=0.5, label=f"n={ns}")
            for ns in legend_ns
        ]
        leg1 = ax_dots.legend(handles=legend_handles,
                              title="Sample count", loc="lower right",
                              fontsize=8, title_fontsize=9, framealpha=0.9)
        ax_dots.add_artist(leg1)

    ax_dots.legend(loc="upper right", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"  Saved NeurIPS dot: {output_path}")


# ---------------------------------------------------------------------------
# V9 — Allen Hierarchy Dendrogram: green/red vs chance, thickness = n
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# V9 — Allen Hierarchy Dendrogram (NeurIPS): paired dots per node
# ---------------------------------------------------------------------------

def plot_dendrogram_neurips(pruned_tree, per_class_acc, output_path, title="",
                             sample_counts=None, depth_summary=None):
    """
    Scipy-style dendrogram with accuracy on Y-axis.

    Layout (matches reference sketch)
    ----------------------------------
    Y-axis  : balanced accuracy (%) at each depth level — 0 at bottom, 100 at top
    X-axis  : leaf regions at bottom, grouped by family
    Branches: U-shaped connections — horizontal bar at depth's balanced accuracy,
              vertical stems connecting children (monotonically increasing to root)
    Dashed red lines at each depth = chance baseline (1/n_classes at that depth)

    Requires depth_summary from propagate_label_accuracies() for correct Y-positions.
    """

    n_classes  = len(per_class_acc)
    random_acc = 100.0 / n_classes if n_classes else 1.0

    # ── 1. Assign leaf x-positions (DFS, siblings sorted by acc desc) ─────
    leaf_order = []

    def assign_x(node):
        children = node.get("c", [])
        children_sorted = sorted(children, key=lambda c: -c.get("acc", 0))
        if not children_sorted:
            leaf_order.append(node["a"])
            return
        for c in children_sorted:
            assign_x(c)

    assign_x(pruned_tree)
    n_leaves = len(leaf_order)
    leaf_positions = {a: float(i) for i, a in enumerate(leaf_order)}

    # ── 2. Compute node x-center = mean of descendant leaf positions ──────
    node_x = {}

    def compute_x(node):
        children = node.get("c", [])
        if not children:
            node_x[node["a"]] = leaf_positions[node["a"]]
            return node_x[node["a"]]
        xs = [compute_x(c) for c in children]
        node_x[node["a"]] = float(np.mean(xs))
        return node_x[node["a"]]

    compute_x(pruned_tree)

    # ── 3. Sample counts per node ─────────────────────────────────────────
    node_samples = {}

    def compute_samples(node):
        a = node["a"]
        children = node.get("c", [])
        if not children:
            sc = sample_counts.get(a, 1) if sample_counts else 1
            node_samples[a] = max(sc, 1)
            return node_samples[a]
        total = sum(compute_samples(c) for c in children)
        node_samples[a] = total
        return total

    compute_samples(pruned_tree)
    max_sc = max(node_samples.values()) if node_samples else 1

    def dot_size(acronym, base=30, scale=200):
        sc = node_samples.get(acronym, 1)
        return base + (sc / max_sc) * scale

    # ── 4. Identify top-level families (depth 5) for coloring ─────────────
    family_info = {}  # leaf_acronym -> (family_acronym, family_color)

    def assign_family(node, fam_a=None, fam_color="#888888"):
        d = node.get("d", 0)
        if d == 5:
            fam_a = node["a"]
            fam_color = node.get("cl", "#888888")
        children = node.get("c", [])
        if not children:
            family_info[node["a"]] = (fam_a or "?", fam_color)
        for c in children:
            assign_family(c, fam_a, fam_color)

    assign_family(pruned_tree)

    # Family spans for separators
    family_spans = {}  # fam_acronym -> (x_min, x_max, color)
    for leaf_a, (fa, fc) in family_info.items():
        x = leaf_positions[leaf_a]
        if fa not in family_spans:
            family_spans[fa] = [x, x, fc]
        else:
            family_spans[fa][0] = min(family_spans[fa][0], x)
            family_spans[fa][1] = max(family_spans[fa][1], x)

    # Node -> family color mapping (inherit from leaves)
    node_family_color = {}

    def assign_node_color(node):
        a = node["a"]
        children = node.get("c", [])
        if not children:
            _, fc = family_info.get(a, ("?", "#888888"))
            node_family_color[a] = fc
            return fc
        child_colors = [assign_node_color(c) for c in children]
        # If all children same family color, use it; otherwise grey
        if len(set(child_colors)) == 1:
            node_family_color[a] = child_colors[0]
        else:
            node_family_color[a] = "#aaaaaa"
        return node_family_color[a]

    assign_node_color(pruned_tree)

    # ── 5. Figure ─────────────────────────────────────────────────────────
    fig_w = max(18, n_leaves * 0.22 + 4)
    fig_w = min(fig_w, 36)
    fig, ax = plt.subplots(figsize=(fig_w, 9))

    CYAN = "#00bcd4"

    # ── 6. Y-position = per-node propagated recall ───────────────────────
    # Each node's acc comes from propagate_label_accuracies(): both true and
    # predicted labels are remapped to the ancestor at that node's depth,
    # then per-class recall is computed. This is guaranteed monotonically
    # non-decreasing going up the tree (coarser depth → higher accuracy),
    # because merging fine-grained labels can only help or stay the same.

    def node_y(node):
        """Y position = node's own propagated recall (%)."""
        return node.get("acc", 0) * 100

    # ── 7. Draw U-shaped dendrogram branches + node labels ───────────────
    # Horizontal bar at parent's propagated recall, vertical stems to children.
    # Monotonic: parent always >= children (label propagation guarantees this).

    def draw_branches(node):
        a = node["a"]
        children = node.get("c", [])
        y_parent = node_y(node)
        nx_ = node_x[a]
        branch_color = node_family_color.get(a, "#aaa")

        if children:
            child_sorted = sorted(children, key=lambda c: node_x[c["a"]])
            xl = node_x[child_sorted[0]["a"]]
            xr = node_x[child_sorted[-1]["a"]]

            # Horizontal bar at parent's propagated recall
            ax.plot([xl, xr], [y_parent, y_parent],
                    color=branch_color, linewidth=1.5,
                    solid_capstyle="round", zorder=3)

            # Node label with accuracy above the horizontal bar
            ax.text(nx_, y_parent + 0.8, f"{a} ({y_parent:.0f}%)",
                    ha="center", va="bottom",
                    fontsize=5, color=branch_color, fontweight="bold",
                    alpha=0.9, zorder=7)

            for c in children:
                y_child = node_y(c)
                cx = node_x[c["a"]]
                c_color = node_family_color.get(c["a"], branch_color)
                # Vertical stem: child recall down to parent recall
                ax.plot([cx, cx], [y_child, y_parent],
                        color=c_color, linewidth=1.2,
                        solid_capstyle="round", zorder=3)
                draw_branches(c)

    draw_branches(pruned_tree)

    # ── 8. Leaf labels at bottom ──────────────────────────────────────────
    for leaf_a in leaf_order:
        x = leaf_positions[leaf_a]
        _, fc = family_info.get(leaf_a, ("?", "#888888"))
        try:
            rgb = _hex_to_rgb01(fc)
        except Exception:
            rgb = (0.3, 0.3, 0.3)
        leaf_acc = per_class_acc.get(leaf_a, 0) * 100
        ax.text(x, -2.5, f"{leaf_a} ({leaf_acc:.0f}%)",
                ha="right", va="top", fontsize=5,
                rotation=60, color=rgb, fontweight="bold")

    # ── 9. Vertical family separators + top labels ────────────────────────
    all_accs = []
    def _collect_accs(node):
        all_accs.append(node.get("acc", 0) * 100)
        for c in node.get("c", []):
            _collect_accs(c)
    _collect_accs(pruned_tree)
    max_y = max(all_accs) if all_accs else 100
    for fam, (x_min, x_max, fcol) in family_spans.items():
        mid_x = (x_min + x_max) / 2
        sep_x = x_min - 0.5

        if sep_x > 0:
            ax.axvline(sep_x, color="#4a90d9", linewidth=1.0,
                       linestyle="--", zorder=1, alpha=0.4)

        try:
            rgb = _hex_to_rgb01(fcol)
        except Exception:
            rgb = (0.3, 0.3, 0.8)

        ax.text(mid_x, max_y + 5, fam, ha="center", va="bottom", fontsize=8,
                fontweight="bold", color=rgb,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor=fcol, linewidth=0.8, alpha=0.9))

    # ── 10. Axes styling ─────────────────────────────────────────────────
    min_y = min(all_accs) if all_accs else 0
    ax.set_xlim(-1.5, n_leaves + 0.5)
    ax.set_ylim(min_y - 12, max_y + 15)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_xlabel("Brain regions (grouped by Allen family, sorted by accuracy)",
                  fontsize=9, labelpad=10)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    # ── 11. Legend ─────────────────────────────────────────────────────────
    legend_handles = [
        plt.Line2D([0], [0], color="#888", linewidth=1.5,
                   label="Per-node propagated recall"),
    ]
    if sample_counts:
        legend_handles += [
            plt.Line2D([0], [0], color="#aaa", linewidth=0.7,
                       label="small dot = few samples"),
            plt.Line2D([0], [0], color="#aaa", linewidth=2.5,
                       label="large dot = many samples"),
        ]
    ax.legend(handles=legend_handles, loc="upper right",
              fontsize=8, framealpha=0.92,
              title="Node encoding", title_fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"  Saved dendrogram: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_json", default=None,
                        help="Path to results.json (auto-detected from --eval_dir if not set)")
    parser.add_argument("--eval_dir", default=None,
                        help="Eval output dir. Auto-recovers results.json from eval_progress.pt if missing.")
    parser.add_argument("--atlas_html", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--mode", default="linear")
    parser.add_argument("--split", default="test")
    parser.add_argument("--versions", default="all",
                        help="Comma-separated: sunburst,sunburst_static,grouped_bar,depth_acc or 'all'")
    parser.add_argument("--predictions_npz", default=None,
                        help="Path to predictions_*.npz for sample counts (auto-detected if not set)")
    parser.add_argument("--centroids_json", default=None,
                        help="Path to class_centroids.json for distance-based plots")
    parser.add_argument("--max_k", type=int, default=10,
                        help="Max K for depth top-K plot (default: 10)")
    parser.add_argument("--horizontal_labels", action="store_true",
                        help="Sunburst: make all text labels horizontal and larger")
    parser.add_argument("--outer_label_fontsize", type=float, default=5.0,
                        help="Sunburst: fontsize for outer leaf labels (default 5.0)")
    parser.add_argument("--outer_label_elevation", type=float, default=0.4,
                        help="Sunburst: extra radial distance from outer ring to labels (default 0.4)")
    parser.add_argument("--class_names_metadata", default=None,
                        help="Path to dataset metadata.pkl with fine_id_to_acr. "
                             "Required for eval_valloss layout (no results.json); "
                             "defaults to compact_atlas_lp_eval/metadata.pkl.")
    args = parser.parse_args()

    # Resolve eval_dir / results_json
    if args.eval_dir and not args.results_json:
        args.results_json = os.path.join(args.eval_dir, "results.json")
    elif args.results_json and not args.eval_dir:
        args.eval_dir = os.path.dirname(args.results_json)
    elif not args.results_json and not args.eval_dir:
        parser.error("Provide --results_json or --eval_dir")

    # Detect eval_valloss layout: eval_summary.json + embeddings/*_linear_preds.npz
    eval_summary_path = (os.path.join(args.eval_dir, "eval_summary.json")
                         if args.eval_dir else None)
    is_valloss_layout = (not os.path.exists(args.results_json)
                         and eval_summary_path
                         and os.path.exists(eval_summary_path))

    if is_valloss_layout:
        print(f"  Detected eval_valloss layout: {eval_summary_path}")
        with open(eval_summary_path) as f:
            summary = json.load(f)
        num_classes = summary["num_classes"]
        if args.mode not in summary["results"]:
            print(f"ERROR: mode '{args.mode}' not in eval_summary. "
                  f"Available: {list(summary['results'].keys())}")
            sys.exit(1)
        mode_summary = summary["results"][args.mode]
        bal_acc = (mode_summary.get("per_set_bal_acc", {}).get(args.split)
                   or mode_summary.get(f"{args.split}_bal_acc", 0.0))

        # Load class names from dataset metadata.pkl
        if args.class_names_metadata is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            alphabrain_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
            args.class_names_metadata = os.path.join(
                alphabrain_root,
                "blind_localization/data/atlas_data/compact_atlas_lp_eval/metadata.pkl",
            )
        if not os.path.exists(args.class_names_metadata):
            print(f"ERROR: metadata.pkl not found at {args.class_names_metadata}")
            sys.exit(1)
        with open(args.class_names_metadata, "rb") as f:
            meta_pkl = pickle.load(f)
        fid2acr = meta_pkl.get("fine_id_to_acr", {})
        if not fid2acr:
            print(f"ERROR: fine_id_to_acr not in {args.class_names_metadata}")
            sys.exit(1)
        class_names = sorted(set(fid2acr.values()))
        if len(class_names) != num_classes:
            print(f"WARNING: class_names count {len(class_names)} != "
                  f"num_classes {num_classes} in eval_summary")

        # Resolve predictions NPZ under embeddings/ — names follow
        # eval_linear_probe.py: val_{mode}_preds.npz and test_{set}_{mode}_preds.npz
        if args.predictions_npz is None:
            split_to_file = {
                "test": f"test_test_{args.mode}_preds.npz",
                "val": f"val_{args.mode}_preds.npz",
                "train": f"test_train_{args.mode}_preds.npz",
            }
            if args.split in split_to_file:
                npz_name = split_to_file[args.split]
            elif args.split.startswith("test_fold"):
                npz_name = f"test_{args.split}_{args.mode}_preds.npz"
            else:
                npz_name = f"{args.split}_{args.mode}_preds.npz"
            args.predictions_npz = os.path.join(args.eval_dir, "embeddings", npz_name)

        # Synthesize minimal data dict; per_class_acc is computed later from NPZ
        data = {
            "metadata": {"class_names": class_names, "num_classes": num_classes},
            "results": {args.mode: {f"{args.split}_per_class_acc": {},
                                    f"{args.split}_bal_acc": bal_acc}},
        }
        mode_data = data["results"][args.mode]
        per_class_acc = {}
    else:
        # Auto-recover from eval_progress.pt if results.json is missing
        if not os.path.exists(args.results_json):
            print(f"  results.json not found at {args.results_json}")
            if args.eval_dir and os.path.exists(os.path.join(args.eval_dir, "eval_progress.pt")):
                print(f"  Attempting recovery from eval_progress.pt...")
                ok = recover_from_eval_progress(args.eval_dir, mode=args.mode)
                if not ok:
                    print("ERROR: Recovery failed")
                    sys.exit(1)
            else:
                print("ERROR: No results.json or eval_progress.pt found")
                sys.exit(1)

        with open(args.results_json) as f:
            data = json.load(f)

        meta = data["metadata"]
        class_names = meta["class_names"]
        num_classes = meta["num_classes"]

        if args.mode not in data["results"]:
            print(f"ERROR: mode '{args.mode}' not found. Available: {list(data['results'].keys())}")
            sys.exit(1)

        mode_data = data["results"][args.mode]
        per_class_key = f"{args.split}_per_class_acc"
        if per_class_key not in mode_data:
            print(f"ERROR: '{per_class_key}' not found")
            sys.exit(1)

        per_class_acc = mode_data[per_class_key]
        bal_acc = mode_data.get(f"{args.split}_bal_acc", 0)

    # Load atlas
    if args.atlas_html is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        for c in [os.path.join(script_dir, "..", "..", "allen_atlas_hierarchy.html"),
                   os.path.join(script_dir, "..", "allen_atlas_hierarchy.html")]:
            if os.path.exists(c):
                args.atlas_html = c
                break
        if args.atlas_html is None:
            print("ERROR: Cannot find allen_atlas_hierarchy.html")
            sys.exit(1)

    atlas = load_atlas_from_html(args.atlas_html)
    lookup = build_lookup(atlas)

    keep_set = set(class_names)
    pruned = prune_tree(atlas, keep_set)

    # Load predictions NPZ — needed for correct label propagation
    sample_counts = {}
    true_labels_arr = None
    pred_labels_arr = None
    npz_path = args.predictions_npz
    if npz_path is None:
        results_dir = os.path.dirname(args.results_json)
        candidate = os.path.join(results_dir, f"predictions_{args.mode}.npz")
        if os.path.exists(candidate):
            npz_path = candidate

    if npz_path and os.path.exists(npz_path):
        npz_data = np.load(npz_path)
        id_to_name = {i: name for i, name in enumerate(class_names)}

        labels_key = f"{args.split}_labels"
        preds_key  = f"{args.split}_preds"
        # Fallback: eval_valloss NPZ files store plain 'labels'/'preds' keys
        if labels_key not in npz_data and "labels" in npz_data:
            labels_key = "labels"
        if preds_key not in npz_data and "preds" in npz_data:
            preds_key = "preds"

        if labels_key in npz_data:
            true_labels_arr = npz_data[labels_key]
            unique, counts = np.unique(true_labels_arr, return_counts=True)
            for lid, cnt in zip(unique, counts):
                name = id_to_name.get(int(lid), f"id_{lid}")
                sample_counts[name] = int(cnt)
            print(f"  Loaded labels from {npz_path}: {len(sample_counts)} classes")

        if preds_key in npz_data:
            pred_labels_arr = npz_data[preds_key]
            print(f"  Loaded predictions: {len(pred_labels_arr)} samples")
        else:
            print(f"  WARNING: '{preds_key}' not in NPZ — "
                  f"available keys: {list(npz_data.keys())}")
    else:
        if npz_path:
            print(f"  WARNING: NPZ not found at {npz_path}")
        else:
            print("  WARNING: No predictions NPZ found — using legacy mean-of-leaves accuracy")

    # ── Load logits (for depth_topk, distance_topk, distance_error) ─────
    logits_tensor = None
    results_dir = os.path.dirname(args.results_json)
    logits_path = os.path.join(results_dir, f"logits_{args.mode}_{args.split}.pt")
    if os.path.exists(logits_path):
        import torch
        logits_tensor = torch.load(logits_path, map_location="cpu", weights_only=False)
        print(f"  Loaded logits: {logits_path} shape={tuple(logits_tensor.shape)}")
    else:
        print(f"  No logits found at {logits_path}")

    # ── Load centroids (for distance_topk, distance_error) ────────────────
    centroids = None
    if args.centroids_json and os.path.exists(args.centroids_json):
        centroids = _load_centroids(args.centroids_json)
        print(f"  Loaded centroids: {len(centroids)} classes from {args.centroids_json}")
    else:
        # Auto-detect
        for candidate in [
            os.path.join(results_dir, "class_centroids.json"),
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "..", "data", "allen_ccf", "class_centroids_5k.json"),
        ]:
            if os.path.exists(candidate):
                centroids = _load_centroids(candidate)
                print(f"  Auto-loaded centroids: {len(centroids)} classes from {candidate}")
                break

    # ── Compute node accuracies ────────────────────────────────────────────
    depth_summary = None
    if true_labels_arr is not None and pred_labels_arr is not None:
        print("  Using label propagation (correct depth-wise accuracy)")
        per_class_acc, depth_summary = propagate_label_accuracies(
            pruned, true_labels_arr, pred_labels_arr, class_names, lookup
        )
    else:
        print("  Using legacy aggregate_accuracies (mean of leaf recalls — "
              "underestimates coarse depths). Provide predictions NPZ for correct results.")
        aggregate_accuracies(pruned, per_class_acc)

    output_dir = args.output_dir or os.path.dirname(args.results_json)
    os.makedirs(output_dir, exist_ok=True)

    suffix = f"{args.mode}_{args.split}"
    title_base = (f"{args.mode.replace('_', ' ').title()} — {args.split} "
                  f"(bal_acc={bal_acc*100:.1f}%, {num_classes} classes)")

    all_versions = ["sunburst", "sunburst_static", "grouped_bar", "depth_acc"]
    if logits_tensor is not None and depth_summary:
        all_versions.append("depth_topk")
    if logits_tensor is not None and centroids is not None:
        all_versions.extend(["distance_topk", "distance_error"])
    versions = (args.versions.split(",") if args.versions != "all"
                else all_versions)

    print(f"Generating hierarchy plots: {suffix}")
    print(f"  Classes: {num_classes}, bal_acc: {bal_acc*100:.1f}%")
    print(f"  Output: {output_dir}")

    # Print depth aggregation summary
    for depth in [5, 6, 7, 8]:
        groups = group_classes_by_ancestor(class_names, lookup, depth)
        agg = {k: np.mean([per_class_acc.get(c, 0) for c in v]) * 100
               for k, v in groups.items()}
        top3 = sorted(agg.items(), key=lambda x: -x[1])[:3]
        print(f"  Depth {depth} ({len(agg)} groups): top = "
              + ", ".join(f"{k} {v:.1f}%" for k, v in top3))

    for v in versions:
        v = v.strip()
        if v == "sunburst":
            plot_sunburst_plotly(
                pruned, per_class_acc,
                os.path.join(output_dir, f"hierarchy_sunburst_{suffix}.html"),
                title=f"Sunburst: {title_base}",
            )
        elif v == "grouped_bar":
            plot_grouped_bar(
                per_class_acc, class_names, lookup,
                os.path.join(output_dir, f"hierarchy_grouped_bar_{suffix}.png"),
                title=f"Grouped Bar: {title_base}",
                sample_counts=sample_counts,
            )
        elif v == "dot_neurips":
            plot_dot_neurips(
                pruned, per_class_acc,
                os.path.join(output_dir, f"hierarchy_dot_neurips_{suffix}.png"),
                title=f"Dot Hierarchy: {title_base}",
                sample_counts=sample_counts,
            )
        elif v == "dendrogram":
            plot_dendrogram_neurips(
                pruned, per_class_acc,
                os.path.join(output_dir, f"hierarchy_dendrogram_{suffix}.png"),
                title=f"Allen Hierarchy Dendrogram: {title_base}",
                sample_counts=sample_counts,
                depth_summary=depth_summary,
            )
        elif v == "sunburst_static":
            plot_sunburst_static(
                pruned, per_class_acc,
                os.path.join(output_dir, f"hierarchy_sunburst_{suffix}.png"),
                title=f"Sunburst: {title_base}",
                depth_summary=depth_summary,
                horizontal_labels=args.horizontal_labels,
                outer_label_fontsize=args.outer_label_fontsize,
                outer_label_elevation=args.outer_label_elevation,
            )
        elif v == "depth_acc":
            if depth_summary:
                plot_depth_accuracy(
                    depth_summary,
                    os.path.join(output_dir, f"hierarchy_depth_acc_{suffix}.png"),
                    title=f"Label Propagation: {title_base}",
                )
            else:
                print("  Skipping depth_acc — no label propagation data (need predictions NPZ)")
        elif v == "depth_topk":
            if logits_tensor is not None and depth_summary and true_labels_arr is not None:
                plot_depth_topk(
                    depth_summary, logits_tensor, true_labels_arr, class_names, lookup,
                    os.path.join(output_dir, f"hierarchy_depth_topk_{suffix}.png"),
                    title=f"Depth Top-K: {title_base}", max_k=args.max_k,
                )
            else:
                print("  Skipping depth_topk — need logits + predictions NPZ")
        elif v == "distance_topk":
            if logits_tensor is not None and centroids is not None and true_labels_arr is not None:
                plot_distance_topk(
                    logits_tensor, true_labels_arr, class_names, centroids,
                    os.path.join(output_dir, f"distance_topk_{suffix}.png"),
                    title=f"Distance Top-K: {title_base}",
                )
            else:
                print("  Skipping distance_topk — need logits + centroids")
        elif v == "distance_error":
            if logits_tensor is not None and centroids is not None and true_labels_arr is not None:
                plot_distance_error(
                    logits_tensor, true_labels_arr, class_names, centroids, lookup,
                    os.path.join(output_dir, f"distance_error_{suffix}.png"),
                    title=f"Distance Error: {title_base}",
                )
            else:
                print("  Skipping distance_error — need logits + centroids")
        else:
            print(f"  Unknown version: {v}")

    print("Done!")


if __name__ == "__main__":
    main()