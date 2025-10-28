import streamlit as st
import os, yaml, numpy as np, cv2, torch, torchvision.transforms as T
from utils.backbone import FeatureExtractor
from utils.patchcore import embeddings_from_feats
from utils.viz import heatmap_from_scores, overlay_heatmap

st.set_page_config(page_title="Anomaly Detection — PatchCore", layout="wide")
st.title("🔍 PatchCore-style Anomaly Detection")

with open('configs/defaults.yaml','r') as f:
    CFG = yaml.safe_load(f)

col1, col2 = st.columns(2)
bank_path = st.sidebar.text_input("Memory bank", "memory/bank.pkl")
resize_long = st.sidebar.number_input("Resize long side", 128, 1024, CFG['infer']['resize_long'], step=32)
sigma = st.sidebar.number_input("Heatmap sigma", 1, 20, CFG['infer']['heat_sigma'])

uploaded = col1.file_uploader("Upload an image", type=['png','jpg','jpeg'])

if uploaded is not None:
    bank = torch.load(bank_path, map_location='cpu')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FeatureExtractor(layers=tuple(CFG['features']['layers'])).to(device).eval()
    preprocess = T.Compose([T.ToTensor(),
                            T.Normalize(mean=[0.485,0.456,0.406],
                                        std=[0.229,0.224,0.225])])
    data = uploaded.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)[..., ::-1]  # BGR->RGB
    orig = img.copy()
    # resize
    h, w = img.shape[:2]
    if max(h,w) > resize_long:
        if h >= w:
            img = cv2.resize(img, (int(w*resize_long/h), resize_long))
        else:
            img = cv2.resize(img, (resize_long, int(h*resize_long/w)))
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = net(x)
        Z, hw = embeddings_from_feats(feats, normalize=bool(CFG['features']['normalize']))
    scores = bank.score(Z)
    heat = heatmap_from_scores(hw, scores, sigma=sigma)
    overlay = overlay_heatmap(orig, heat, alpha=0.5)

    col1.subheader("Input")
    col1.image(orig, use_column_width=True)
    col2.subheader("Anomaly Heatmap")
    col2.image(overlay, use_column_width=True)
else:
    st.info("Build a memory bank first: `python scripts/build_memory_bank.py --normal_dir data/normals`")
