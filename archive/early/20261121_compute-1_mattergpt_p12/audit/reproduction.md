# CPU 复现入口

P12 原运行目录设定只读保留。另建目录并复用已核验的包、六个 UPF 和四个 CIF，先执行 `sha256sum -c audit/technical_contract.sha256` 与 `sha256sum -c audit/workflow_pre_execution.sha256`。依赖见 [运行版本](runtime_versions.log)。不可把既有任务目录复制到新复跑的 calculations 路径。

```bash
source src/qe_env.sh
export OMPI_MCA_oob_tcp_if_include=lo OMPI_MCA_btl_tcp_if_include=lo
pilot_python=@WORKSPACE@/alm/.venv/bin/python
"$pilot_python" src/benchmark.py
"$pilot_python" src/workflow.py
"$pilot_python" src/verify.py
"$pilot_python" src/summarize.py
"$pilot_python" src/render_reports.py
```

复跑需符合现有 CPU 资源授权，并记录软件、主机和数据 SHA，确认同一计算合同。脚本从所在目录确定项目根；环境加载开源系统库和独立解包目录，本机 MPI 需要回环 socket 权限。每个已存在的任务 ID 会被拒绝，无覆盖恢复。四个 CIF 可由 `src/assets.py structures` 按原 P11 冻结清单重建目录前提下校验导入。
