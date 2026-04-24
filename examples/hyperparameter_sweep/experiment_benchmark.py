from asi.atomic.benchmark_mujoco import benchmark_mjpy, benchmark_mjpy_multiprocess, benchmark_mjwarp
import tyro

STEPS = [1000, 3000, 10000, 30000, 100000, 300000, 1000000]
NWORLD = [1, 3, 8, 12, 15, 30]
def perform_mjpy(task_xml: str):
    for nworld in NWORLD:
        for step in STEPS:
            result = benchmark_mjpy(task_xml, step, nworld)
            print(f"mjpy,{nworld},{step},{result}", flush=True)

def perform_mjpy_multiprocess(task_xml: str):
    for nworld in NWORLD:
        for step in STEPS:
            result = benchmark_mjpy_multiprocess(task_xml, step, nworld)
            print(f"mjpy_mp,{nworld},{step},{result}", flush=True)

def perform_warp(task_xml: str):
    for nworld in NWORLD:
        for step in STEPS:
            result = benchmark_mjwarp(task_xml, step, nworld)
            print(f"warp,{nworld},{step},{result}", flush=True)

def main(task_xml: str = "/Users/mk/DEV/src/mine/asi/assets/unimal/task.xml"):
    """Run benchmark experiments and output results as CSV.

    Args:
        task_xml: Path to the task XML file
    """
    print("benchmark,nworld,steps,steps_per_iteration", flush=True)
    perform_mjpy(task_xml)
    perform_mjpy_multiprocess(task_xml)
    perform_warp(task_xml)

if __name__ == "__main__":
    tyro.cli(main)