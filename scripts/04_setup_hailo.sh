#!/usr/bin/env bash
# Install Hailo-8 (AI HAT+) software and build a PATCHED hailo_pci driver for kernel 6.18.
# Why: hailort-pcie-driver 4.23.0 calls find_vma() without mmap_read_lock -> WARN + failed DMA
# mapping on kernel 6.18. This patch takes the lock around find_vma. Re-run after every kernel update.
set -euo pipefail
sudo apt-get install -y hailo-all linux-headers-$(uname -r)
B="$(mktemp -d)"; cp -r /usr/src/hailort-pcie-driver "$B/drv"; cd "$B/drv"
python3 - <<'PY'
p='linux/vdma/memory.c'; s=open(p).read()
if 'mmap_read_lock(current->mm);\n        vma = find_vma' not in s:
    s=s.replace("        vma = find_vma(current->mm, addr_or_fd);\n","        mmap_read_lock(current->mm);\n        vma = find_vma(current->mm, addr_or_fd);\n",1)
    s=s.replace("            addr_or_fd = ret;\n        }\n    }\n","            addr_or_fd = ret;\n        }\n        mmap_read_unlock(current->mm);\n    }\n",1)
    s=s.replace('                ret = -EFAULT;\n                goto cleanup;','                ret = -EFAULT;\n                mmap_read_unlock(current->mm);\n                goto cleanup;',1)
    s=s.replace('dmabuf\\n");\n                goto cleanup;','dmabuf\\n");\n                mmap_read_unlock(current->mm);\n                goto cleanup;',1)
    open(p,'w').write(s)
PY
make -C "/lib/modules/$(uname -r)/build" M="$PWD/linux/pcie" modules
K=$(uname -r); sudo mkdir -p /lib/modules/$K/updates
sudo cp linux/pcie/hailo_pci.ko /lib/modules/$K/updates/ && sudo depmod -a
sudo rmmod hailo_pci 2>/dev/null || true; sudo modprobe hailo_pci
hailortcli fw-control identify | head -8
