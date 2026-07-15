# AI Infra — 拆分推理安全研究项目 Makefile
SHELL := /bin/bash
CONDA_ACTIVATE := source $$(conda info --base)/etc/profile.d/conda.sh && conda activate ai_infra

.PHONY: setup q1 q2 q3 q4 all clean

# 一键环境搭建
setup:
	bash setup_env.sh

# Q1: 安全方案研究 + 攻击 PoC
q1:
	$(CONDA_ACTIVATE) && bash Q1_landscape/run.sh

# Q2: 拆分推理实现 + GSM8K 评测
q2:
	$(CONDA_ACTIVATE) && bash Q2_build/run.sh

# Q3: 网络模拟 + 优化 + benchmark
q3:
	$(CONDA_ACTIVATE) && bash Q3_optimize/run.sh

# Q4: 性能预测 + 校准
q4:
	$(CONDA_ACTIVATE) && bash Q4_projection/run.sh

# 运行所有 PoC
all: q1 q2 q3 q4
	@echo "✅ 所有 PoC 运行完毕"

# 清理临时产物
clean:
	rm -rf results/ logs/ __pycache__/ .pytest_cache/
