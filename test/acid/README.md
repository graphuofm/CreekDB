# ACID checks

Three programs that test the database from outside, through `creekdb/creekdb.h` only. They were written on 2026-11-17 by
someone who had not written the engine's write path, as an independent check of it.

| Program | What it checks |
|---|---|
| `acid_check` | Random statements and transactions against a model in host memory. After every unit the database holds exactly what the model holds; a statement the model says must fail fails and leaves nothing; another connection sees the last commit; the state survives closing, reopening and checkpoints. With `--ack-file` it can be killed and restarted. |
| `acid_concurrent` | Several connections move money between accounts, increment counters and race for the same primary key. Balances sum to the same total in every snapshot and match the log of transfers; no increment is lost or applied twice; one connection wins a key. |
| `acid_refint` | Connections create and delete nodes and their edges at the same time. No edge outlives one of its nodes. |

`ctest -R '^Acid\.'` runs five short cases. The long runs:

```bash
test/acid/sweep.sh 1 20 4 --units 600 --indexes                 # 20 seeds, 4 at a time
test/acid/sweep.sh 1 8 4 --units 500 --indexes --cpu-threshold 0   # every write on the GPU path
test/acid/sweep.sh 1 8 3 --units 400 --indexes --segment-log2 6 --checkpoint-bytes 4096 --reopen-every 20
test/acid/crash.sh 31 12                                        # one writer, 12 kills
test/acid/ccrash.sh 61 10 6                                     # 6 concurrent writers, 10 kills
```

A failure prints the seed, the unit and the last 40 statements; the same seed and options reproduce it.

What these do not cover: temporal tables, `COPY`, `ALTER`, several node and relationship tables, relationship
multiplicities, property types other than INT64 and STRING (a separate round trip of every type through the WAL and
checkpoints was done by hand on 2026-11-17 and agreed), memory pressure, and a GPU fault in the middle of a commit.
