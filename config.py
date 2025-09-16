# config.py
import os
from dotenv import load_dotenv

# Tải các biến từ file .env vào môi trường của hệ thống
load_dotenv()

# API Keys
MATHPIX_APP_ID = os.getenv("MATHPIX_APP_ID")
MATHPIX_APP_KEY = os.getenv("MATHPIX_APP_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # Use same key as test_gemini_ocr.py
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Kiểm tra xem các key đã được thiết lập chưa
if not all([MATHPIX_APP_ID, MATHPIX_APP_KEY, GEMINI_API_KEY]):
    raise ValueError("One or more API keys are missing. Please check your .env file.")

# OpenAI specific check (optional for backwards compatibility)
if OPENAI_API_KEY and OPENAI_API_KEY == "your_openai_api_key_here":
    print("Warning: Please replace the placeholder OpenAI API key with your actual key.")

# Pipeline Thresholds
# Ngưỡng confidence cho từng từ để quyết định có cần review không
WORD_CONFIDENCE_THRESHOLD = 0.9 

# Chiều cao mục tiêu khi phóng to ảnh gửi cho Gemini
GEMINI_IMAGE_TARGET_HEIGHT = 100

# Ngưỡng confidence để loại bỏ hoàn toàn các "từ" rỗng (nhiễu OCR)
EMPTY_WORD_CONFIDENCE_THRESHOLD = 0.03

# Số pixel lề (padding) thêm vào mỗi chiều khi cắt ảnh review
CROP_PADDING_PIXELS = 20

# Thư mục để lưu các ảnh cần review
REVIEW_IMAGES_OUTPUT_DIR = "review_images"

# --- PROMPT CHO GEMINI ---
# Di chuyển prompt ra đây để dễ quản lý và thay đổi
GEMINI_VALIDATION_PROMPT_VI = """
Bạn là một chuyên gia thẩm định OCR. Nhiệm vụ của bạn là phân tích một loạt các hình ảnh, mỗi ảnh chứa một từ hoặc một biểu thức toán học. Với mỗi ảnh, bạn sẽ nhận được kết quả OCR từ một hệ thống khác (Mathpix).

Hướng dẫn của bạn:
1.  **Phân tích gạch xóa:** Kiểm tra kỹ xem trong ảnh có bất kỳ dấu hiệu gạch, xóa nào không.
2.  **So sánh với Mathpix:** Đối chiếu hình ảnh với "Kết quả OCR của Mathpix" được cung cấp.
3.  **Đưa ra phán quyết:**
    *   Nếu có gạch xóa, hãy OCR phần văn bản không bị xóa (nếu có). Nếu toàn bộ bị xóa, kết quả OCR là chuỗi rỗng.
    *   Nếu không có gạch xóa, hãy xác định xem kết quả của Mathpix có hoàn toàn chính xác không.
    *   Nếu Mathpix sai, hãy cung cấp kết quả OCR đúng của bạn.

Bạn BẮT BUỘC phải trả lời bằng một đối tượng JSON. Đối tượng JSON phải chứa một khóa duy nhất là "validations", là một danh sách các đối tượng thẩm định. Mỗi đối tượng trong danh sách tương ứng với một hình ảnh bạn nhận được, theo đúng thứ tự. Không bao gồm bất kỳ văn bản hay định dạng markdown nào khác trong phản hồi của bạn.

Đây là một ví dụ về "Kết quả OCR của Mathpix": '{mathpix_text}'
"""

# Cú pháp để đánh dấu các phần không chắc chắn
UNCERTAIN_MARKUP_START = r"{\color{red}\textbf{"
UNCERTAIN_MARKUP_END = r"}}"

print("Configuration loaded successfully.")