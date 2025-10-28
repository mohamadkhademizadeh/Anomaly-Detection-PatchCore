import argparse, os, glob, yaml, numpy as np, cv2, torch, torchvision.transforms as T
from utils.backbone import FeatureExtractor
from utils.patchcore import embeddings_from_feats
from utils.image_io import read_rgb, resize_long
from utils.viz import heatmap_from_scores, overlay_heatmap

def main(args):
    cfg = yaml.safe_load(open(args.config,'r'))
    layers = tuple(cfg['features']['layers'])
    normalize = bool(cfg['features']['normalize'])
    resize_long_side = int(cfg['infer']['resize_long'])
    k = int(cfg['infer']['k'])
    sigma = int(cfg['infer']['heat_sigma'])

    bank = torch.load(args.bank, map_location='cpu')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FeatureExtractor(layers=layers).to(device).eval()
    preprocess = T.Compose([T.ToTensor(),
                            T.Normalize(mean=[0.485,0.456,0.406],
                                        std=[0.229,0.224,0.225])])

    os.makedirs(args.out, exist_ok=True)
    for p in glob.glob(os.path.join(args.images, "*.*")):
        img = read_rgb(p)
        orig = img.copy()
        img = resize_long(img, resize_long_side)
        x = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feats = net(x)
            Z, hw = embeddings_from_feats(feats, normalize=normalize)
        scores = bank.score(Z)  # numpy length H*W
        heat = heatmap_from_scores(hw, scores, sigma=sigma)
        # resize to original
        heat_vis = cv2.resize((heat*255).astype('uint8'), (orig.shape[1], orig.shape[0]))
        overlay = overlay_heatmap(orig, heat, alpha=0.5)
        base = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(args.out, f"{base}_heat.png"), heat_vis)
        cv2.imwrite(os.path.join(args.out, f"{base}_overlay.png"), overlay[..., ::-1])  # RGB->BGR
        print("wrote", base)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--bank", default="memory/bank.pkl")
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="configs/defaults.yaml")
    args = ap.parse_args()
    main(args)
