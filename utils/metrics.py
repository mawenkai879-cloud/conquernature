from prettytable import PrettyTable
import torch
import numpy as np
import os
import torch.nn.functional as F
import logging
 
from prettytable import PrettyTable
import torch
import numpy as np
import os
import torch.nn.functional as F
import logging


def rank(similarity, q_pids, g_pids, max_rank=10, get_mAP=True):
    if get_mAP:
        indices = torch.argsort(similarity, dim=1, descending=True)
    else:
        # acclerate sort with topk
        _, indices = torch.topk(
            similarity, k=max_rank, dim=1, largest=True, sorted=True
        )  # q * topk
    pred_labels = g_pids[indices.cpu()]  # q * k
    matches = pred_labels.eq(q_pids.view(-1, 1))  # q * k

    all_cmc = matches[:, :max_rank].cumsum(1) # cumulative sum
    all_cmc[all_cmc > 1] = 1
    all_cmc = all_cmc.float().mean(0) * 100
    # all_cmc = all_cmc[topk - 1]

    if not get_mAP:
        return all_cmc, indices

    num_rel = matches.sum(1)  # q
    tmp_cmc = matches.cumsum(1)  # q * k

    inp = [tmp_cmc[i][match_row.nonzero()[-1]] / (match_row.nonzero()[-1] + 1.) for i, match_row in enumerate(matches)]
    mINP = torch.cat(inp).mean() * 100

    tmp_cmc = [tmp_cmc[:, i] / (i + 1.0) for i in range(tmp_cmc.shape[1])]
    tmp_cmc = torch.stack(tmp_cmc, 1) * matches
    AP = tmp_cmc.sum(1) / num_rel  # q
    mAP = AP.mean() * 100

    return all_cmc, mAP, mINP, indices

def get_metrics(similarity, qids, gids, n_, retur_indices=False):
    t2i_cmc, t2i_mAP, t2i_mINP, indices = rank(similarity=similarity, q_pids=qids, g_pids=gids, max_rank=10, get_mAP=True)
    t2i_cmc, t2i_mAP, t2i_mINP = t2i_cmc.numpy(), t2i_mAP.numpy(), t2i_mINP.numpy()
    if retur_indices:
        return [n_, t2i_cmc[0], t2i_cmc[4], t2i_cmc[9], t2i_mAP, t2i_mINP, t2i_cmc[0]+ t2i_cmc[4]+ t2i_cmc[9]], indices
    else:
        return [n_, t2i_cmc[0], t2i_cmc[4], t2i_cmc[9], t2i_mAP, t2i_mINP, t2i_cmc[0]+ t2i_cmc[4]+ t2i_cmc[9]]


class Evaluator():
    def __init__(self, img_loader, txt_loader, dataset_name=None, coco_eval_mode="5k"):
        self.img_loader = img_loader # gallery
        self.txt_loader = txt_loader # query
        self.dataset_name = dataset_name
        self.coco_eval_mode = coco_eval_mode
        self.logger = logging.getLogger("CONQUER.eval")

    def _compute_embedding(self, model):
        model = model.eval()
        device = next(model.parameters()).device

        qids, gids, qfeats, gfeats = [], [], [], []
        # text
        for pid, caption in self.txt_loader:
            caption = caption.to(device)
            with torch.no_grad():
                text_feat = model.encode_text(caption).cpu()
            qids.append(pid.view(-1)) # flatten 
            qfeats.append(text_feat)
        qids = torch.cat(qids, 0)
        qfeats = torch.cat(qfeats, 0)

        # image
        for pid, img in self.img_loader:
            img = img.to(device)
            with torch.no_grad():
                img_feat = model.encode_image(img).cpu()
            gids.append(pid.view(-1)) # flatten 
            gfeats.append(img_feat)
        gids = torch.cat(gids, 0)
        gfeats = torch.cat(gfeats, 0)
        return qfeats.cpu(), gfeats.cpu(), qids.cpu(), gids.cpu()
    
    def _compute_embedding_tse(self, model):
        model = model.eval() 
        device = next(model.parameters()).device

        qids, gids, qfeats, gfeats = [], [], [], []
        # text
        for pid, caption in self.txt_loader:
            caption = caption.to(device)
            with torch.no_grad():
                text_feat = model.encode_text_tse(caption).cpu()
            qids.append(pid.view(-1)) # flatten 
            qfeats.append(text_feat)
        qids = torch.cat(qids, 0)
        qfeats = torch.cat(qfeats, 0)

        # image
        for pid, img in self.img_loader:
            img = img.to(device)
            with torch.no_grad():
                img_feat = model.encode_image_tse(img).cpu()
            gids.append(pid.view(-1)) # flatten 
            gfeats.append(img_feat)
        gids = torch.cat(gids, 0)
        gfeats = torch.cat(gfeats, 0) 
        return qfeats.cpu(), gfeats.cpu(), qids.cpu(), gids.cpu()
    
    def eval(self, model, i2t_metric=False):
        qfeats, gfeats, qids, gids = self._compute_embedding(model)
        qfeats = F.normalize(qfeats, p=2, dim=1) # text features
        gfeats = F.normalize(gfeats, p=2, dim=1) # image features
        sims_bse = qfeats @ gfeats.t()
  
        vq_feats, vg_feats, _, _ = self._compute_embedding_tse(model)
        vq_feats = F.normalize(vq_feats, p=2, dim=1) # text features
        vg_feats = F.normalize(vg_feats, p=2, dim=1) # image features
        sims_tse = vq_feats@vg_feats.t()
        
        sims_dict = {
            'CONQUER': (sims_bse+sims_tse)/2
        }

        # For COCO, evaluate both 1k and 5k from the same embeddings.
        if self.dataset_name == "COCO":
            modes = ["1k", "5k"]
        else:
            modes = [self.coco_eval_mode]

        top1_by_mode = {}
        for mode in modes:
            top1_by_mode[mode] = self._eval_and_log(sims_dict, qids, gids, mode, i2t_metric)

        # Use 1k top1 for checkpoint selection when available (COCO), else the only mode.
        if self.dataset_name == "COCO":
            return top1_by_mode.get("1k", next(iter(top1_by_mode.values())))
        return top1_by_mode[modes[0]]

    def _eval_and_log(self, sims_dict, qids, gids, mode, i2t_metric=False):
        table = PrettyTable(["task", "R1", "R5", "R10", "mAP", "mINP", "rSum"])
        rs = None
        for key in sims_dict.keys():
            sims = sims_dict[key]
            if self.dataset_name == "COCO" and mode == "1k":
                rs, i2t_row = self._eval_coco_1k(sims, qids, gids, key, i2t_metric=i2t_metric)
            else:
                rs = get_metrics(sims, qids, gids, f'{key}-t2i', False)
                i2t_row = None
                if i2t_metric:
                    i2t_cmc, i2t_mAP, i2t_mINP, _ = rank(similarity=sims.t(), q_pids=gids, g_pids=qids, max_rank=10, get_mAP=True)
                    i2t_cmc, i2t_mAP, i2t_mINP = i2t_cmc.numpy(), i2t_mAP.numpy(), i2t_mINP.numpy()
                    i2t_row = ['i2t', i2t_cmc[0], i2t_cmc[4], i2t_cmc[9], i2t_mAP, i2t_mINP, i2t_cmc[0] + i2t_cmc[4] + i2t_cmc[9]]
            table.add_row(rs)
            if i2t_row is not None:
                table.add_row(i2t_row)

        table.custom_format["R1"] = lambda f, v: f"{v:.2f}"
        table.custom_format["R5"] = lambda f, v: f"{v:.2f}"
        table.custom_format["R10"] = lambda f, v: f"{v:.2f}"
        table.custom_format["mAP"] = lambda f, v: f"{v:.2f}"
        table.custom_format["mINP"] = lambda f, v: f"{v:.2f}"
        table.custom_format["RSum"] = lambda f, v: f"{v:.2f}"
        if self.dataset_name == "COCO":
            self.logger.info(f'\n[COCO eval_mode={mode}]\n' + str(table))
        else:
            self.logger.info('\n' + str(table))

        return rs[1]

    def _eval_coco_1k(self, sims, qids, gids, key, i2t_metric=False):
        unique_gids = []
        seen = set()
        for gid in gids.tolist():
            if gid not in seen:
                seen.add(gid)
                unique_gids.append(gid)
        fold_size = 1000
        num_folds = len(unique_gids) // fold_size

        t2i_rows = []
        i2t_rows = []
        for fold_idx in range(num_folds):
            fold_gids = unique_gids[fold_idx * fold_size:(fold_idx + 1) * fold_size]
            fold_gid_set = set(fold_gids)
            img_mask = torch.tensor([gid.item() in fold_gid_set for gid in gids], dtype=torch.bool)
            txt_mask = torch.tensor([qid.item() in fold_gid_set for qid in qids], dtype=torch.bool)

            fold_sims = sims[txt_mask][:, img_mask]
            fold_qids = qids[txt_mask]
            fold_gids_tensor = gids[img_mask]

            t2i_rows.append(get_metrics(fold_sims, fold_qids, fold_gids_tensor, f'{key}-t2i', False))
            if i2t_metric:
                i2t_cmc, i2t_mAP, i2t_mINP, _ = rank(similarity=fold_sims.t(), q_pids=fold_gids_tensor, g_pids=fold_qids, max_rank=10, get_mAP=True)
                i2t_cmc, i2t_mAP, i2t_mINP = i2t_cmc.numpy(), i2t_mAP.numpy(), i2t_mINP.numpy()
                i2t_rows.append(['i2t', i2t_cmc[0], i2t_cmc[4], i2t_cmc[9], i2t_mAP, i2t_mINP, i2t_cmc[0] + i2t_cmc[4] + i2t_cmc[9]])

        avg_t2i = self._average_rows(t2i_rows, f'{key}-t2i')
        avg_i2t = self._average_rows(i2t_rows, 'i2t') if i2t_rows else None
        return avg_t2i, avg_i2t

    def _average_rows(self, rows, name):
        values = np.array([row[1:] for row in rows], dtype=np.float64)
        avg = values.mean(axis=0)
        return [name, *avg.tolist()]
