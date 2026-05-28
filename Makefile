# Makefile cho DisDepth Training (2 stages)
# Sử dụng: make <target>

# Định nghĩa các biến
PYTHON = python
CONFIG = configs/config.yaml
CHECKPOINT_DIR = checkpoints_disdepth
LOG_DIR = logs_disdepth

# Mặc định
.DEFAULT_GOAL = help

# Target: hiển thị trợ giúp
help:
	@echo "Các lệnh có sẵn:"
	@echo "  make setup         - Cài đặt dependencies"
	@echo "  make data          - Tạo symlink đến dataset (cần sửa đường dẫn)"
	@echo "  make train-stage1  - Chạy Stage 1: Acclimate teacher (chỉ train FAM)"
	@echo "  make train-stage2  - Chạy Stage 2: Distillation (train student + KD)"
	@echo "  make train-all     - Chạy cả Stage 1 và Stage 2 tuần tự"
	@echo "  make evaluate      - Đánh giá mô hình student tốt nhất"
	@echo "  make infer         - Chạy inference với ảnh mẫu"
	@echo "  make clean         - Xóa thư mục checkpoints và logs"
	@echo "  make clean-all     - Xóa sạch + cache Python"

# Cài đặt thư viện
setup:
	pip install -r requirements.txt
	@echo "Đã cài đặt xong dependencies."

# Tạo symlink đến dataset (chỉnh sửa đường dẫn phù hợp)
data:
	@echo "Tạo symlink đến thư mục dữ liệu KITTI (sửa đường dẫn trong script nếu cần)"
	ln -sf /path/to/your/kitti ./data

# Stage 1: Feature Acclimation
train-stage1:
	@echo "========== BẮT ĐẦU STAGE 1: Feature Acclimation =========="
	$(PYTHON) train.py --config $(CONFIG)
	@echo "Stage 1 hoàn tất. Checkpoint lưu tại $(CHECKPOINT_DIR)/stage1_best.pth"

# Stage 2: Knowledge Distillation (cần stage1 đã chạy xong)
train-stage2:
	@echo "========== BẮT ĐẦU STAGE 2: Knowledge Distillation =========="
	$(PYTHON) train2.py --config $(CONFIG)
	@echo "Stage 2 hoàn tất. Checkpoint student tốt nhất lưu tại $(CHECKPOINT_DIR)/stage2_best.pth"

# Chạy tuần tự cả 2 stage
train-all: train-stage1 train-stage2
	@echo "Hoàn thành toàn bộ quá trình training."

# Đánh giá mô hình trên tập test
evaluate:
	@echo "Đánh giá mô hình student..."
	$(PYTHON) utils/evaluate.py --checkpoint $(CHECKPOINT_DIR)/stage2_best.pth

# Inference với ảnh mẫu
infer:
	@echo "Chạy inference trên ảnh mẫu (cần chỉnh sửa đường dẫn ảnh trong infer.py)"
	$(PYTHON) utils/infer.py --checkpoint $(CHECKPOINT_DIR)/stage2_best.pth --input sample.jpg

# Dọn dẹp thư mục chứa checkpoint và log
clean:
	rm -rf $(CHECKPOINT_DIR) $(LOG_DIR)
	@echo "Đã xóa $(CHECKPOINT_DIR) và $(LOG_DIR)"

# Dọn dẹp toàn bộ (bao gồm cache Python)
clean-all: clean
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	@echo "Đã dọn sạch cache Python."

# Phòng trường hợp file config chưa có
$(CONFIG):
	@echo "File cấu hình $(CONFIG) không tồn tại. Hãy tạo file config trước."
	exit 1