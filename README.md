# Giải pháp tối ưu nhằm tối ưu chất lượng QoE và dung năng (Throughput) của hệ thống truyền SVC video qua kênh CR-RSMA đường lên Uplink

## Mô hình hệ thống

Hệ thống gồm nhiều Primary User (PU) và Secondary User (SU). Step 1 ghép cặp
PU-SU theo điều kiện admission của CR-RSMA. Step 2 tối ưu công suất SU và
rate-splitting cho các cặp đã chọn. Step 3 dùng throughput sau Step 2 để chọn
lớp video SVC/SVC-like theo VMAF.

Luồng xử lý:

```text
Step 1: PU-SU admission
  -> chọn các cặp PU-SU khả thi

Step 2: CR-RSMA power allocation
  -> tối ưu alpha, tính theta, SINR, R1/R2/R3
  -> có xét nhiễu liên cụm giữa các cặp PU-SU

Step 3: Video layer allocation
  -> chọn lớp video theo throughput SU và VMAF
```

## Cấu trúc code

```text
src/
  phy/                         # capacity, SIC, CR-RSMA helpers
  app/                         # video ladder, VMAF helper, reconstruction helper
  steps/
    admission/                 # Step 1: PU-SU pairing/admission
    power_allocation/          # Step 2: power allocation + inter-pair interference
    video_layer_allocation/    # Step 3: video layer selection by VMAF

configs/                       # YAML configs for each step
tests/                         # focused unit tests
requirements.txt               # Python dependencies
```

