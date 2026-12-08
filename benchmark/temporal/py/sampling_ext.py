#!/usr/bin/env python3
"""External sampling baselines for BM-22, BM-T04, BM-T07. Each subcommand prints 'key value' lines that
tbench reads; times are the system's own sampling call, data loading excluded.

  cugraph <edge.csv> <seeds.csv> <fan,out> <runs> <random|last>     (env creekdb-py) temporal neighbor sample forward in time
  tgl <edge.csv> <seeds.csv> <fan,out> <threads> <runs> <sampler dir>      (env tbench-py) TGL ParallelSampler, recent, prop_time
  tgb-loader <edge.csv> <seeds out> <size> <batch> <max batches>           (env tbench-py) official LastNeighborLoader
  tgb-neg <edge.csv> <kind> <k> <max positives> <neg seeds out>            (env tbench-py) official NegativeEdgeGenerator
"""
import os, sys, time, json
import numpy as np


def load_edges(path):
    import pandas as pd

    a = pd.read_csv(path, usecols=[0, 1, 2], dtype=np.int64).to_numpy()
    return a[:, 0], a[:, 1], a[:, 2]


def load_seeds(path):
    import pandas as pd

    a = pd.read_csv(path, usecols=[0, 1], dtype=np.int64).to_numpy()
    return a[:, 0], a[:, 1]


def stats(times):
    t = sorted(times)
    print("runs", len(t))
    print("median_ms", t[len(t) // 2])
    print("min_ms", t[0])
    print("max_ms", t[-1])


def cmd_cugraph(args):
    import cupy as cp
    import rmm
    import pylibcugraph as pg

    src, dst, tt = load_edges(args[0])
    sv, st = load_seeds(args[1])
    fan = np.array([int(x) for x in args[2].split(",")], dtype=np.int32)
    runs = int(args[3])
    selection = args[4]
    # Bounded: rmm's default pool takes half of the free device memory of a GPU shared with others.
    limit = int(os.environ.get("TB_EXTERNAL_GPU_BYTES", 2 << 30)) // 256 * 256
    rmm.reinitialize(pool_allocator=True, initial_pool_size=min(limit, 512 << 20), maximum_pool_size=limit)
    rh = pg.ResourceHandle()
    t0 = time.time()
    props = pg.GraphProperties(is_symmetric=False, is_multigraph=True)
    eid = cp.arange(len(src), dtype=cp.int64)
    g = pg.SGGraph(rh, props, cp.asarray(src, dtype=cp.int64), cp.asarray(dst, dtype=cp.int64),
                   edge_id_array=eid, edge_start_time_array=cp.asarray(tt, dtype=cp.int64),
                   store_transposed=False, renumber=True, do_expensive_check=False)
    print("build_ms", (time.time() - t0) * 1000)
    seeds = cp.asarray(sv, dtype=cp.int64)
    # cuGraph's window floor is inclusive, ours and guide/01's rule strict: t > t0. Temporal sampling there requires
    # disjoint sampling: each seed its own label, which is what one query per seed means on our side.
    start = cp.asarray(st + 1, dtype=cp.int64)
    labels = cp.arange(len(sv) + 1, dtype=cp.int64)
    times = []
    rows = None
    for r in range(runs + 1):
        t0 = time.time()
        out = pg.neighbor_sample(
            rh, g, seeds, fan, starting_vertex_start_times=start, starting_vertex_label_offsets=labels, with_replacement=False,
            do_expensive_check=False, disjoint_sampling=True, return_hops=True, renumber=False, compression="COO",
            random_state=42 + r, temporal_sampling_comparison="strictly_increasing", neighbor_selection=selection)
        ms = (time.time() - t0) * 1000
        if r > 0:
            times.append(ms)
        if r == 0:
            maj, mi = out["majors"], out["minors"]
            rows = int(len(maj))
            print("keys", ",".join(out.keys()))
            # label_hop_offsets: labels x hops + 1 positions. Rows per hop; and the temporal rule on the first hop.
            off = cp.asnumpy(out["label_hop_offsets"])
            h = len(fan)
            print("offsets", len(off), "labels", len(sv), "hops", h)
            for k in range(h):
                print(f"rows_hop{k}", int((off[k + 1 :: h][: len(sv)] - off[k :: h][: len(sv)]).sum()))
            edge_times = cp.asnumpy(out["edge_start_time"])
            viol = 0
            for l in range(len(sv)):
                a, b = int(off[l * h]), int(off[l * h + 1])
                viol += int((edge_times[a:b] <= st[l]).sum())
            print("first_hop_time_violations", viol)
            first_end = off[1 :: h][: len(sv)]
            first_begin = off[0 :: h][: len(sv)]
            mi = cp.asnumpy(out["minors"])
            sum_t = sum_n = 0
            for l in range(len(sv)):
                a, b = int(first_begin[l]), int(first_end[l])
                sum_t += int(edge_times[a:b].sum())
                sum_n += int(mi[a:b].sum())
            print("first_hop_sum_time", sum_t)
            print("first_hop_sum_node", sum_n)
    print("rows", rows)
    stats(times)


def build_csr(src, dst, tt):
    """Adjacency of the destination side: for each v its in-edges (src -> v) sorted by time (eid = position)."""
    order = np.lexsort((np.arange(len(dst)), tt, dst))
    n = int(max(src.max(), dst.max())) + 1
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, dst + 1, 1)
    indptr = np.cumsum(indptr)
    return indptr.astype(np.int32), src[order].astype(np.int32), order.astype(np.int32), tt[order].astype(np.float32)


def cmd_tgl(args):
    """args: edge.csv seeds.csv fan threads runs samplerdir mode batchRoots. Roots go to sample() batch by batch in
    stream order, its intended use: its time pointers assume non-decreasing root times. mode recent: one layer, last k
    (TGN config). mode uniform: TGAT config (random in time, edge time carries over, no pointers after layer 1)."""
    sys.path.insert(0, args[5])
    from sampler_core import ParallelSampler

    src, dst, tt = load_edges(args[0])
    sv, st = load_seeds(args[1])
    fan = [int(x) for x in args[2].split(",")]
    threads, runs, mode, batch = int(args[3]), int(args[4]), args[6], int(args[7])
    indptr, indices, eid, ts = build_csr(src, dst, tt)
    print("time_span", int(tt.max() - tt.min()))
    print("float32_exact", int(tt.max() < 2**24))
    recent = mode == "recent"
    s = ParallelSampler(indptr.tolist(), indices.tolist(), eid.tolist(), ts.tolist(), threads, 1, len(fan), fan, recent, False, 1, 0.0)
    batches = []
    for b in range(0, len(sv), batch):
        batches.append((sv[b:b + batch].astype(np.int32).tolist(), st[b:b + batch].astype(np.float32).tolist()))
    times = []
    rows = 0
    sum_eid = 0
    for r in range(runs + 1):
        s.reset()
        total = 0.0
        rows = 0
        sum_eid = 0
        for roots, rts in batches:
            t0 = time.time()
            s.sample(roots, rts)
            total += time.time() - t0
            for block in s.get_ret():
                e = block.eid()
                rows += len(e)
                sum_eid += int(e.sum())
        if r > 0:
            times.append(total * 1000)
    print("rows", rows)
    print("sum_eid", sum_eid)
    if recent and len(fan) == 1:
        # What the code computes: for k from the last edge at or before tau, down to but excluding the segment's first
        # edge and at most k steps, those strictly before tau (float32). Counted here apart from its answer.
        want = 0
        want_eid = 0
        k = fan[0]
        for v, t in zip(sv, st.astype(np.float32)):
            a, z = int(indptr[v]), int(indptr[v + 1])
            if a == z:
                continue
            e = int(np.searchsorted(ts[a:z], t, side="right")) + a - 1
            e = max(e, a)
            for j in range(e, max(a, e - k), -1):
                if ts[j] < t:
                    want += 1
                    want_eid += int(eid[j])
        print("rows_by_its_definition", want)
        print("sum_eid_by_its_definition", want_eid)
    stats(times)


def cmd_tgb_loader(args):
    """TGN / TGB's LastNeighborLoader. Pass 1 (answers): events inserted one at a time, so that a node with more than
    `size` interactions in a batch does not lose any to the loader's position-modulo table. Pass 2 (time): insert per
    batch as the official examples do; query time and insert time are reported apart."""
    import torch
    from torch_geometric.nn.models.tgn import LastNeighborLoader

    src, dst, _ = load_edges(args[0])
    size, batch, maxb = int(args[2]), int(args[3]), int(args[4])
    n = int(max(src.max(), dst.max())) + 1
    s, d = torch.from_numpy(src), torch.from_numpy(dst)
    end = min(len(src), batch * maxb)
    loader = LastNeighborLoader(n, size=size, device="cpu")
    loader.reset_state()
    out = open(args[1], "w")
    out.write("v,t0,rows,sum_nbr\n")
    for b in range(0, end, batch):
        sb, db = s[b:b + batch], d[b:b + batch]
        ids = torch.cat([sb, db]).unique()
        n_id, edge_index, e_id = loader(ids)
        nbr, who = n_id[edge_index[0]], n_id[edge_index[1]]
        cnt = torch.zeros(n, dtype=torch.int64).index_add_(0, who, torch.ones_like(who))
        sm = torch.zeros(n, dtype=torch.int64).index_add_(0, who, nbr)
        for v in ids.tolist():
            out.write(f"{v},{b},{int(cnt[v])},{int(sm[v])}\n")
        for i in range(len(sb)):
            loader.insert(sb[i:i + 1], db[i:i + 1])
    out.close()
    loader = LastNeighborLoader(n, size=size, device="cpu")
    loader.reset_state()
    qt, it = 0.0, 0.0
    queries = rows = nb = 0
    for b in range(0, end, batch):
        sb, db = s[b:b + batch], d[b:b + batch]
        ids = torch.cat([sb, db]).unique()
        t0 = time.time()
        n_id, edge_index, e_id = loader(ids)
        t1 = time.time()
        loader.insert(sb, db)
        t2 = time.time()
        qt += t1 - t0
        it += t2 - t1
        queries += len(ids)
        rows += edge_index.shape[1]
        nb += 1
    print("batches", nb)
    print("queries", queries)
    print("rows", rows)
    print("query_ms", qt * 1000)
    print("insert_ms", it * 1000)


def cmd_tgb_neg(args):
    import torch
    from torch_geometric.data import TemporalData
    from tgb.linkproppred.negative_generator import NegativeEdgeGenerator

    src, dst, tt = load_edges(args[0])
    kind, k, maxp = args[1], int(args[2]), int(args[3])
    m = len(src)
    # TGB's split: the times at the 70% and 85% quantiles of the stream (sorted by time).
    split_time = int(tt[int(m * 0.7)])
    train_end = int(np.searchsorted(tt, split_time, side="left"))
    val_end = int(np.searchsorted(tt, tt[int(m * 0.85)], side="left"))
    first_dst, last_dst = int(dst.min()), int(dst.max())
    print("first_dst", first_dst)
    print("last_dst", last_dst)
    data = TemporalData(src=torch.from_numpy(src[val_end:val_end + maxp]), dst=torch.from_numpy(dst[val_end:val_end + maxp]),
                        t=torch.from_numpy(tt[val_end:val_end + maxp]))
    hist = TemporalData(src=torch.from_numpy(src[:train_end]), dst=torch.from_numpy(dst[:train_end]), t=torch.from_numpy(tt[:train_end]))
    gen = NegativeEdgeGenerator("tbench", first_dst, last_dst, num_neg_e=k, strategy=kind, rnd_seed=42, historical_data=hist if kind == "hist_rnd" else None)
    import tempfile, os, pickle
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "neg.pkl")
        t0 = time.time()
        gen.generate_negative_samples(data, "test", tmp + "/")
        ms = (time.time() - t0) * 1000
        names = os.listdir(tmp)
        path = os.path.join(tmp, names[0])
        ev = pickle.load(open(path, "rb"))
    print("positives", len(data.src))
    print("total_ms", ms)
    sizes = [len(x) for x in ev.values()]
    print("mean_negatives", float(np.mean(sizes)))
    with open(args[4], "w") as g:
        g.write("v,t0,dst,rng_seed,split\n")
        for i in range(len(data.src)):
            g.write(f"{int(data.src[i])},{int(data.t[i])},{int(data.dst[i])},42,{split_time}\n")
    # Totals the protocol determines, to compare with ours: all negatives, and those the source saw in training.
    hist_set = {}
    for s, d in zip(src[:train_end].tolist(), dst[:train_end].tolist()):
        hist_set.setdefault(s, set()).add(d)
    tot = seen = 0
    for (s, d, t), neg in ev.items():
        hs = hist_set.get(int(s), ())
        for x in neg:
            tot += 1
            seen += int(x) in hs
    print("negatives_count", tot)
    print("historical_count", seen)
    print("distinct_positive_keys", len(ev))


if __name__ == "__main__":
    {"cugraph": cmd_cugraph, "tgl": cmd_tgl, "tgb-loader": cmd_tgb_loader, "tgb-neg": cmd_tgb_neg}[sys.argv[1]](sys.argv[2:])
