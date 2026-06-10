import pandas as pd
import os

def create_mock_data():
    file_path = 'data/dataset_luat_lao_dong.csv'
    out_path = 'data/mock_law.csv'
    
    if not os.path.exists(file_path):
        print(f"Error: {file_path} does not exist.")
        return
        
    df = pd.read_csv(file_path)
    
    if 'tinh_trang_hieu_luc' in df.columns:
        mock_df = df[df['tinh_trang_hieu_luc'] == 'Còn hiệu lực'].head(10)
    else:
        print("Column 'tinh_trang_hieu_luc' not found, just taking first 10 rows.")
        mock_df = df.head(10)
        
    mock_df.to_csv(out_path, index=False)
    print(f"Successfully created {out_path} with {len(mock_df)} rows.")

if __name__ == "__main__":
    create_mock_data()
