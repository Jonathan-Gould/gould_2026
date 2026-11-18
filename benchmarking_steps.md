Steps to benchmark:

https://docs.kernel.org/admin-guide/cpu-isolation.html
https://git.kernel.org/pub/scm/linux/kernel/git/frederic/cpunoise.git/

* copy the menuentry 'ubuntu' block from /boot/grub/grub.cfg to /etc/grub.d/40_custom
* change the entry name to 'benchmark mode' or similar, change the menuentry id (e.g. gnulinux-simple -> gnulinux-benchmark)
* remove quiet and splash if you want (you can watch the kernel boot messages)
* add the isol options on the end of the `linux` line
* `sudo update-grub`
* if you update the kernel, you will need to redo these steps, as the kernel version is hardcoded here

```
lscpu -e # use the cores with the highest MAXMHZ
# lstopo is a good visualization too
"isolcpus=domain,8-11 nohz_full=8-11 irqaffinity=0-7,12-31 systemd.unit=multi-user.target nosmt"
```

```bash
lscpu -e=CPU,CORE,ONLINE # check which are online and which are hyperthreaded

cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
cat /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference

echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference

sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer 
sudo systemctl stop snapd.service snapd.socket
sudo systemctl stop cron

sudo nmcli networking off
ping 8.8.8.8 # test if networking is really off

mamba activate gould_2026
which python

make -B -n output/benchmark_prosvd_kf.csv # this just gets the command to run for this repo

# %%

for i in 0-11 8,10 8-11; do
  for j in 1 2 4; do
    for k in {1..2}; do
      echo sudo nice -n -20 su jgould -c "JAX_ENABLE_X64=False JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=$j taskset -c $i /home/jgould/miniconda3/envs/gould_2026/bin/python figure_code/benchmarking/record_benchmark_run.py --output output/benchmark_prosvd_kf.csv --dimred_type prosvd"  
    done
  done
done
# %%

JAX_ENABLE_X64=False JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 8-11 /home/jgould/miniconda3/envs/gould_2026/bin/python figure_code/benchmarking/record_benchmark_run.py --output output/benchmark_prosvd_kf.csv --dimred_type prosvd

sudo nmcli networking on
reboot
```

Each invocation appends a row to `output/benchmark_runs.csv` (override with
`--option-table-output PATH`). It records the boot command line, process affinity,
CPU settings, thread environment, Git state, benchmark configuration, software
versions, and JAX backend/dtype. JSON-valued cells hold structured settings;
`metadata_errors` lists settings that could not be collected. The manifest
records failed runs as well as successful runs.

Each successful run saves an immutable timing CSV with its run ID in the name
and updates the requested `--output` path with the latest timings. The manifest's
`timing_file` column identifies the per-run CSV. CPU affinity and frequency
settings are snapshots, not proof of exclusive core use or actual frequency;
IRQ affinity and isolation settings likewise do not rule out interference.
