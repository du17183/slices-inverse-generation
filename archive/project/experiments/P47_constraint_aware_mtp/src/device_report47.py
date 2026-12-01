"""Add measured device and recovery accounting to the scientific reports."""
from study47 import DATA, HERE, data, dump


def main():
    r=data(DATA/"gpu_receipt.json")
    side=data(DATA/"gpu3_route.json")
    start=data(DATA/"gpu_start.json")
    shard=data(DATA/"gpu3_receipt.json")
    final=data(DATA/"gpu3_recovery_receipt.json")
    partial=data(DATA/"gpu3_a6_recovery_endpoint.json")
    assert not final["target_processes_at_exit"] and not shard["target_processes_at_exit"]
    overlap=max(0,min(start["start_s"]+r["gpu0_elapsed_s"],side["start_s"]+shard["elapsed_s"])-
                max(start["start_s"],side["start_s"]))
    s=f'''
## 双卡调度与恢复实耗

GPU0 用时 {r['gpu0_elapsed_s']/60:.2f} 分钟，GPU3 并行与续跑分别用时 {r['gpu3_parallel_elapsed_s']/60:.2f} 和 {r['gpu3_recovery_elapsed_s']/60:.2f} 分钟。合计 **{r['elapsed_s']/3600:.5f} GPU·h**，观察到双卡重叠 {overlap/60:.2f} 分钟。只有一套科学运行，因此没有额外串行反事实的实测耗时。

GPU3 的工程回放共 64 条，完整词元 ID 逐位匹配 GPU0。GPU3 并行完成了 A0/A1/A2/A3。GPU0 出现该阶段未授权的 PID 662988 后，原始资源守卫停止其采样。GPU3 核验最终 A6 权重上首个 20 请求批的完整 token 一致后恢复，只生成 A6 C2 原剩余的 360 条和 A4 的 1,000 条。科学主结果仍为同一名单的 7,000+1,000，历史 140 条和所有其他已完成臂均复用。工程复核请求与主结果分开。

A6 C2 的前 140 条单批计时留在退出进程内，未生成完整计时报表。按 C0 完成到 GPU0 最末完成批文件的 mtime 区间补记 {partial['gpu0_prior_timing_span_s']:.2f} 秒，并加到 GPU3 的实测连续耗时中。该时间包含导出等附加开销。GPU 设备差和共享条件也会影响实测时间，相关吞吐只作工程尺度比较。GPU3 退出时无计算进程，GPU0 原异常快照保留当时两个外部 PID。

[GPU0 原停止证据](../logs/gpu0_resource_stop_after_a6_partial/gpu_receipt.json) · [GPU3 并行记录](../data/gpu3_receipt.json) · [GPU3 接续记录](../data/gpu3_recovery_receipt.json) · [完整预算](../data/gpu_receipt.json)。
'''
    p=HERE/"reports/P47_compute_efficiency.md"
    text=p.read_text().replace("GPU compute-1 / 0，实际用卡","compute-1 的 0、3 卡合计实际占用")
    p.write_text(text+s)
    readme=HERE/"README.md"
    text=readme.read_text().replace("工程 64 请求","工程回放与初检 148 请求")
    readme.write_text(text)
    dump(DATA/"dual_device_actual_accounting.json",dict(gpu_hours=r["elapsed_s"]/3600,overlap_s=overlap,
           planned_parallel_arms=shard["admitted"],recovery_resampled_existing_for_engineering=20,
           previously_generated_formal_reused=partial["gpu0_requests"],
           resumed_new_a6_c2=partial["gpu3_requests"]))
    print("Dual device accounting validated",r["elapsed_s"]/3600,flush=True)


if __name__=="__main__":
    main()
