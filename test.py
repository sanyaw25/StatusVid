from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import auc, roc_curve, precision_recall_curve
from tqdm import tqdm
from model import Model
from dataset import Dataset
import umap
import numpy as np
import sys

# Safe argparse import
import option
args = option.parse_args()  # won’t break if run in API

MODEL_LOCATION = 'saved_models/'
MODEL_NAME = '888tiny'
MODEL_EXTENSION = '.pkl'


def test(dataloader, model, args=None, device='cuda', name="training", main=False, return_scores=False):
    model.to(device)
    plt.clf()
    all_scores = []

    with torch.no_grad():
        model.eval()
        pred = []
        labels = []
        feats = []

        for _, inputs in tqdm(enumerate(dataloader), desc="Testing"):
            labels += inputs[1].cpu().detach().tolist()
            input_tensor = inputs[0].to(device)
            scores, feat = model(input_tensor)
            scores = torch.sigmoid(scores).squeeze()

            # Convert to list, handle batch size = 1
            if scores.dim() == 0:
                pred_ = [scores.item()]
            else:
                pred_ = scores.cpu().detach().tolist()
            feats += feat.cpu().detach().tolist()
            pred += pred_
            all_scores += pred_

        # For full dataset evaluation
        if len(set(labels)) > 1:
            fpr, tpr, _ = roc_curve(labels, pred)
            roc_auc = auc(fpr, tpr)
            precision, recall, _ = precision_recall_curve(labels, pred)
            pr_auc = auc(recall, precision)
        else:
            roc_auc = float('nan')
            pr_auc = float('nan')

        print(f'PR-AUC: {pr_auc}')
        print(f'ROC-AUC: {roc_auc}')

        # Optional UMAP visualization
        if main:
            feats = np.array(feats)
            fit = umap.UMAP()
            reduced_feats = fit.fit_transform(feats)
            labels = np.array(labels)
            plt.figure()
            plt.scatter(reduced_feats[labels == 0, 0], reduced_feats[labels == 0, 1], c='tab:blue', label='Normal', marker='o')
            plt.scatter(reduced_feats[labels == 1, 0], reduced_feats[labels == 1, 1], c='tab:red', label='Anomaly', marker='*')
            plt.title('UMAP Embedding of Video Features')
            plt.xlabel('UMAP Dimension 1')
            plt.ylabel('UMAP Dimension 2')
            plt.legend()
            plt.savefig(name + "_embed.png", bbox_inches='tight')
            plt.close()

        if return_scores:
            return all_scores  # per-video/batch scores
        return roc_auc, pr_auc


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model_arch == 'base':
        model = Model()
    elif args.model_arch in ['fast', 'tiny']:
        model = Model(ff_mult=1, dims=(32, 32), depths=(1, 1))
    else:
        print('Model architecture not recognized')
        sys.exit()

    # Dataset loader
    test_loader = DataLoader(Dataset(args, test_mode=True),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=False)

    # Load model
    model.load_state_dict(torch.load(MODEL_LOCATION + MODEL_NAME + MODEL_EXTENSION, map_location=device))
    model = model.to(device)

    # Optional summary
    from torchinfo import summary
    summary(model, (1, 192, 16, 10, 10))

    # Run evaluation
    auc = test(test_loader, model, args, device=device, name=MODEL_NAME, main=True)
