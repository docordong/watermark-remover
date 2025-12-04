import streamlit as st
import cv2
import numpy as np

def process_image(image_bytes, threshold_val, is_black_watermark):
    """
    处理图像的核心逻辑
    """
    # 1. 将文件流转换为 OpenCV 格式
    file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1) # BGR 格式
    
    # 2. 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. 创建掩膜 (Mask)
    if is_black_watermark:
        # 如果水印是黑色的，提取低像素值 (小于阈值的部分)
        _, mask = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY_INV)
    else:
        # 如果水印是白色的，提取高像素值 (大于阈值的部分)
        _, mask = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)

    # 4. 膨胀掩膜 (稍微扩大范围以覆盖边缘)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # 5. 图像修复 (Inpainting)
    result = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

    # 6. 转换颜色空间用于 Streamlit 显示 (BGR -> RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    
    return img_rgb, result_rgb, result

# --- 网页界面布局 ---

st.set_page_config(page_title="AI 图片去水印工具", layout="wide")

st.title("🖌️ 图片自动去水印工具 (Web版)")
st.markdown("上传图片，自动识别并去除简单的水印（如日期、白色Logo等）。")

# 侧边栏：控制面板
with st.sidebar:
    st.header("⚙️ 参数设置")
    
    watermark_type = st.radio(
        "水印颜色类型:",
        ("白色/高亮水印", "黑色/深色水印")
    )
    
    is_black = (watermark_type == "黑色/深色水印")
    
    # 阈值滑块：这是调节效果的关键
    threshold = st.slider(
        "识别灵敏度 (阈值)", 
        min_value=0, 
        max_value=255, 
        value=200 if not is_black else 50,
        help="调整此数值以匹配水印的亮度。如果是白色水印，数值越高只识别越白的部分。"
    )
    
    st.info("💡 **提示：** 拖动滑块，直到水印刚刚好消失，但不要让背景变得太模糊。")

# 主界面：上传区
uploaded_file = st.file_uploader("请上传一张图片", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # 处理图片
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("原始图片")
        # 此时并未开始处理，先占位
        
    with col2:
        st.subheader("去水印结果")

    # 执行处理
    try:
        # 为了支持实时调节，每次参数变化都会重新运行这部分
        original_img, cleaned_img, cleaned_bgr = process_image(uploaded_file, threshold, is_black)
        
        # 显示图片
        with col1:
            st.image(original_img, use_container_width=True)
            
        with col2:
            st.image(cleaned_img, use_container_width=True)
            
        # 下载按钮
        # 需要将 OpenCV (NumPy array) 转换回字节流
        is_success, buffer = cv2.imencode(".jpg", cleaned_bgr)
        if is_success:
            st.download_button(
                label="⬇️ 下载处理后的图片",
                data=buffer.tobytes(),
                file_name="cleaned_image.jpg",
                mime="image/jpeg"
            )
            
    except Exception as e:
        st.error(f"处理出错: {e}")
else:
    st.info("👈 请在左侧上传图片开始使用。")