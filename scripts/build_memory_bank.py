import argparse, os, glob, yaml, torch, torchvision.transforms as T
from utils.backbone import FeatureExtractor
from utils.patchcore import embeddings_from_feats, MemoryBank
from utils.image_io import read_rgb, resize_long

def main(args):
    cfg = yaml.safe_load(open(args.config,'r'))
    layers = tuple(cfg['features']['layers'])
    normalize = bool(cfg['features']['normalize'])
    resize_long_side = int(cfg['infer']['resize_long'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FeatureExtractor(layers=layers).to(device).eval()
    preprocess = T.Compose([T.ToTensor(),
                            T.Normalize(mean=[0.485,0.456,0.406],
                                        std=[0.229,0.224,0.225])])

    feats_list = []
    paths = glob.glob(os.path.join(args.normal_dir, "*.*"))
    for p in paths:
        img = read_rgb(p)
        img = resize_long(img, resize_long_side)
        x = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feats = net(x)
            Z, _ = embeddings_from_feats(feats, normalize=normalize)
        feats_list.append(Z.cpu())
        print(f"added {p}: {Z.shape[0]} patches")

    bank = MemoryBank(coreset_fraction=float(cfg['coreset']['fraction']), k=int(cfg['infer']['k']))
    bank.build(feats_list)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(bank, args.out)
    print("Saved memory bank to", args.out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal_dir", required=True)
    ap.add_argument("--out", default="memory/bank.pkl")
    ap.add_argument("--config", default="configs/defaults.yaml")
    args = ap.parse_args()
    main(args)
