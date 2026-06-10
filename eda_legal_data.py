import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

# Bật thanh tiến trình cho pandas
tqdm.pandas()

print("1. Đang tải metadata để lọc trước...")
url_meta = "https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents/resolve/main/data/metadata.parquet"
url_content = "https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents/resolve/main/data/content.parquet"

df_meta = pd.read_parquet(url_meta)
print(f"-> Số dòng metadata gốc: {len(df_meta):,}")

# Chuẩn hóa tên cột về chữ thường và ép kiểu id về string
df_meta.columns = [col.lower() for col in df_meta.columns]
df_meta['id'] = df_meta['id'].astype(str)
df_meta['linh_vuc'] = df_meta['linh_vuc'].fillna('')

# Lọc riêng nhóm Luật Lao động từ metadata trước
df_lao_dong_meta = df_meta[df_meta['linh_vuc'].str.contains('lao động', case=False, na=False)].copy()
lao_dong_ids = df_lao_dong_meta['id'].tolist()
print(f"-> Số văn bản thuộc lĩnh vực Lao động tìm thấy: {len(lao_dong_ids):,}")

print("\n2. Đang tải dữ liệu content (chỉ tải các dòng thuộc lĩnh vực Lao động để tránh tràn RAM)...")
# Sử dụng pushdown filter của PyArrow để chỉ load các id mong muốn
df_content = pd.read_parquet(url_content, filters=[('id', 'in', lao_dong_ids)])
print(f"-> Số dòng content tải về thành công: {len(df_content):,}")

print("\n3. Đang kết hợp dữ liệu (Transform - JOIN)...")
# Ép kiểu cột 'id' về dạng chuỗi (string) ở cả 2 bảng để đồng nhất trước khi JOIN
df_lao_dong_meta['id'] = df_lao_dong_meta['id'].astype(str)
df_content['id'] = df_content['id'].astype(str)

# Gộp 2 bảng lại dựa trên cột khóa chính 'id'
df_lao_dong = pd.merge(df_lao_dong_meta, df_content, on='id', how='inner')
print(f"-> Tổng số văn bản thuộc lĩnh vực Lao động sau khi gộp (có trùng lặp): {len(df_lao_dong):,}")

# Loại bỏ các dòng trùng lặp theo id để tối ưu hóa cho RAG
df_lao_dong = df_lao_dong.drop_duplicates(subset=['id'], keep='first')
print(f"-> Tổng số văn bản sau khi loại bỏ trùng lặp (Deduplicated): {len(df_lao_dong):,}")

print("\n4. Đang bóc tách HTML để đếm số từ (Word Count)...")
# Hàm làm sạch raw HTML để lấy text thuần
def clean_html_and_count_words(raw_html):
    if not isinstance(raw_html, str): return 0
    # Cắt gọn bớt các tag không cần thiết cho nhẹ
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(separator=" ")
    return len(text.split())

# [ĐÃ FIX] Sử dụng đúng cột 'content_html' của dataset
df_lao_dong['word_count'] = df_lao_dong['content_html'].progress_apply(clean_html_and_count_words)

print("\n==========================================")
print(" KẾT QUẢ EDA ĐỂ BỎ VÀO SLIDE THUYẾT TRÌNH")
print("==========================================")

print(f"- Tổng số văn bản pháp luật về Lao động: {len(df_lao_dong):,}")

print("\n- Tình trạng hiệu lực:")
if 'tinh_trang_hieu_luc' in df_lao_dong.columns:
    status_counts = df_lao_dong['tinh_trang_hieu_luc'].value_counts()
    for idx, val in status_counts.items():
        print(f"  + {idx}: {val:,} ({(val/len(df_lao_dong))*100:.1f}%)")

print("\n- Top 5 Loại văn bản phổ biến:")
if 'loai_van_ban' in df_lao_dong.columns:
    type_counts = df_lao_dong['loai_van_ban'].value_counts().head(5)
    for idx, val in type_counts.items():
        print(f"  + {idx}: {val:,} ({(val/len(df_lao_dong))*100:.1f}%)")

print("\n- Thống kê độ dài văn bản (Số từ):")
print(f"  + Trung bình (Mean): {df_lao_dong['word_count'].mean():,.0f} từ/văn bản")
print(f"  + Dài nhất (Max): {df_lao_dong['word_count'].max():,.0f} từ")
print(f"  + Ngắn nhất (Min): {df_lao_dong['word_count'].min():,.0f} từ")

# Lưu dataset đã xử lý vào thư mục data/
df_lao_dong.to_csv("data/dataset_luat_lao_dong.csv", index=False, encoding='utf-8-sig')
print("\n[Thành công] Đã xuất file: data/dataset_luat_lao_dong.csv")