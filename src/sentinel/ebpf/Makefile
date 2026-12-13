# CO-RE eBPF + Live DNS Sensor Build (ARM64 Linux 7.3 + /sys/kernel/btf/vmlinux)
CLANG   ?= clang
CC      ?= gcc
BPFTOOL ?= bpftool
BUILD   ?= $(CURDIR)/../../../build

all: $(BUILD)/hex_sentinel_lsm.bpf.o $(BUILD)/hex-ebpf-sensor

vmlinux.h: /sys/kernel/btf/vmlinux
	$(BPFTOOL) btf dump file /sys/kernel/btf/vmlinux format c > $@

$(BUILD)/hex_sentinel_lsm.bpf.o: hex_sentinel_lsm.bpf.c vmlinux.h
	mkdir -p $(BUILD)
	$(CLANG) -O2 -g -target bpf -D__TARGET_ARCH_arm64 -Wall -Wextra -I. -c $< -o $@

$(BUILD)/hex-ebpf-sensor: hex_ebpf_sensor.c
	mkdir -p $(BUILD)
	$(CC) -O2 -Wall -Wextra $< -o $@ -lbpf -lelf -lz -lpthread

test: $(BUILD)/hex-ebpf-sensor
	$(BUILD)/hex-ebpf-sensor --self-test

clean:
	rm -f vmlinux.h $(BUILD)/hex_sentinel_lsm.bpf.o $(BUILD)/hex-ebpf-sensor

.PHONY: all test clean
