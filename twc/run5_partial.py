"""Test 5, partial run in the sandbox: the registered jobs and edge rule (heldout5_delivery.jobs / edges) restricted to
the planners given on the command line. The Ryzen later runs `heldout5_delivery.py run` on the same CSV, which skips
everything already done. Usage: python twc/run5_partial.py cyc,cluster_patrol --procs 2"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout5_delivery as h5, delivery_runner as dr
if __name__ == "__main__":
    pls = set(sys.argv[1].split(","))
    procs = int(sys.argv[sys.argv.index("--procs") + 1])
    dr.run_all([j for j in h5.jobs() if j[0] in pls], h5.RUNS, procs)
    for _ in range(2):
        ex = {k: v for k, v in h5.edges().items() if k[0] in pls}
        print("edge extension:", ex, flush=True)
        if not ex: break
        dr.run_all([j for j in h5.jobs(ex) if j[0] in pls], h5.RUNS, procs)
    print("PARTIAL RUN COMPLETE", flush=True)
