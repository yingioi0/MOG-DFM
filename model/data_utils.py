import copy
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from config import (DATA_LABELED, DATA_U_ALL, DATA_HYD, DATA_CAT, DATA_AMP,
                    AA_TO_IDX, PAD_TOKEN, MAX_LEN, CLASS_TO_IDX, to_log_conc,
                    IDX_TO_AA, T_EPS, T_EVAL_LO, T_EVAL_HI, N_T_EVAL,
                    MIN_LEVEL_N, LEVEL_MAX_SPAN, from_log_conc, VOCAB_CFM)

def stratified_t(batch_size, device):
    """Sample stratified time steps."""
    permutation = torch.randperm(batch_size, device=device).float()
    offsets = torch.rand(batch_size, device=device)
    t = (permutation + offsets) / batch_size
    return (t * (1.0 - T_EPS)).clamp(0.0, 1.0 - T_EPS)

def eval_t_grid(device):
    """Build the evaluation time grid."""
    return torch.linspace(T_EVAL_LO, T_EVAL_HI, N_T_EVAL, device=device)

@torch.no_grad()
def det_loss(model, dataset, indices, path, loss_fn, device, target_conc,
             target_class, batch_size=128, seed=0, use_data_c=False):
    """Compute the deterministic evaluation loss."""
    was_training = model.training
    model.eval()
    time_grid = eval_t_grid(device)
    cpu_state = torch.random.get_rng_state()
    cuda_state = None
    if device.type == "cuda":
        cuda_state = torch.cuda.get_rng_state(device)
    torch.manual_seed(seed)
    if cuda_state is not None:
        torch.cuda.manual_seed(seed)
    x0_all = torch.randint(
        0, VOCAB_CFM, (len(indices), MAX_LEN), device=device
    )

    loss_sum, n_evals = 0.0, 0
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        token_ids, conc_true, _, class_true = dataset[batch_indices]
        token_ids = token_ids.to(device)
        x0 = x0_all[start:start + batch_size]
        batch_len = token_ids.shape[0]
        if use_data_c:
            conc_norm = conc_true.to(device)
        else:
            conc_norm = (
                target_conc.expand(batch_len, -1).to(device)
                if target_conc is not None
                else None
            )
        class_ids = (
            target_class.expand(batch_len).to(device)
            if target_class is not None
            else class_true.to(device)
        )
        for t in time_grid:
            t_batch = torch.full((batch_len,), float(t), device=device)
            x_t = get_xt(path.sample(x0, token_ids, t_batch))
            logits = model(x_t, t_batch, c=conc_norm, cls=class_ids)
            loss_sum += loss_fn(logits, token_ids, x_t, t_batch).item()
            n_evals += 1

    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    if was_training:
        model.train()
    return loss_sum / n_evals

@torch.no_grad()
def cond_sensitivity(model, dataset, indices, path, device, target_conc,
                     target_class, seed=0, n_t=8):
    """Measure how much the condition changes predictions."""
    was_training = model.training
    model.eval()
    time_grid = eval_t_grid(device)
    time_grid = time_grid[::max(1, len(time_grid) // n_t)][:n_t]
    cpu_state = torch.random.get_rng_state()
    cuda_state = None
    if device.type == "cuda":
        cuda_state = torch.cuda.get_rng_state(device)
    torch.manual_seed(seed)
    if cuda_state is not None:
        torch.cuda.manual_seed(seed)

    token_ids, _, _, class_true = dataset[indices]
    token_ids = token_ids.to(device)
    batch_len = token_ids.shape[0]
    x0 = torch.randint(0, VOCAB_CFM, (batch_len, MAX_LEN), device=device)
    conc_on = target_conc.expand(batch_len, -1).to(device)
    class_ids = (
        target_class.expand(batch_len).to(device)
        if target_class is not None
        else class_true.to(device)
    )

    total_variations = []
    for t in time_grid:
        t_batch = torch.full((batch_len,), float(t), device=device)
        x_t = get_xt(path.sample(x0, token_ids, t_batch))
        probs_on = torch.softmax(
            model(x_t, t_batch, c=conc_on, cls=class_ids), dim=-1
        )
        probs_off = torch.softmax(
            model(x_t, t_batch, c=None, cls=class_ids), dim=-1
        )
        total_variations.append(
            0.5 * (probs_on - probs_off).abs().sum(-1).mean().item()
        )

    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    if was_training:
        model.train()
    half = len(total_variations) // 2
    return {
        "tv": float(np.mean(total_variations)),
        "tv_lo": float(np.mean(total_variations[:half])),
        "tv_hi": float(np.mean(total_variations[half:])),
    }

TRAINABLE_KEYS = ["ada", "c_emb", "cls_emb", "cross_attn", "cross_gate", "null_c"]

def nearest_support(conc_all, has_conc, target_conc, n=32, class_all=None,
                    prefer_class=None, tol=None):
    """Find the nearest labeled samples to the target."""
    labelled_idx = np.where(np.asarray(has_conc, dtype=bool))[0]
    labelled_conc = (
        np.asarray(conc_all)[labelled_idx].astype(np.float64)
        .reshape(len(labelled_idx), -1)[:, 0]
    )
    distances = np.abs(labelled_conc - float(target_conc))
    order = np.argsort(distances)
    nearest_any_class = order[:n]
    if prefer_class is not None and class_all is not None:
        nearest_same_class = np.array([
            index for index in order
            if int(class_all[labelled_idx[index]]) == int(prefer_class)
        ])[:n]
        if len(nearest_same_class) >= min(8, n // 2):
            gap = (
                float(np.median(distances[nearest_same_class]))
                - float(np.median(distances[nearest_any_class]))
            )
            if tol is None or gap <= tol:
                return [
                    int(labelled_idx[index])
                    for index in nearest_same_class
                ]
    return [int(labelled_idx[index]) for index in nearest_any_class]

def adapt_to_condition(model, dataset, indices, path, loss_fn, device,
                       target_conc, target_class, steps=5, lr=5e-2, clip=1.0,
                       batch=None):
    """Adapt a copy of the model to the target condition."""
    fast = copy.deepcopy(model)
    for name, param in fast.named_parameters():
        param.requires_grad = any(key in name for key in TRAINABLE_KEYS)
    trainable_params = [
        param for param in fast.parameters() if param.requires_grad
    ]
    fast.train()
    optimizer = torch.optim.SGD(trainable_params, lr=lr)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch or len(indices),
        shuffle=True,
    )
    trajectory = []
    for _ in range(steps):
        losses = []
        for token_ids, _, _, _ in loader:
            token_ids = token_ids.to(device)
            batch_len, seq_len = token_ids.shape
            conc_norm = (
                target_conc.expand(batch_len, -1).to(device)
                if target_conc is not None
                else None
            )
            class_ids = target_class.expand(batch_len).to(device)
            t = stratified_t(batch_len, device)
            x0 = torch.randint(0, VOCAB_CFM, (batch_len, seq_len), device=device)
            x_t = get_xt(path.sample(x0, token_ids, t))
            logits = fast(x_t, t, c=conc_norm, cls=class_ids)
            loss = loss_fn(logits, token_ids, x_t, t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, clip)
            optimizer.step()
            losses.append(float(loss.item()))
        trajectory.append(float(np.mean(losses)))
    fast.eval()
    return fast, trajectory

def seq_to_ids(seq, max_len=MAX_LEN):
    """Convert a sequence to token ids."""
    token_ids = [AA_TO_IDX[aa] for aa in seq[:max_len] if aa in AA_TO_IDX]
    if len(token_ids) < max_len:
        token_ids += [PAD_TOKEN] * (max_len - len(token_ids))
    return token_ids

def ids_to_seq(token_ids):
    """Convert token ids to a sequence."""
    chars = []
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id == PAD_TOKEN:
            break
        chars.append(IDX_TO_AA.get(token_id, ""))
    return "".join(chars)

class PeptideDataset(Dataset):
    def __init__(self, seqs, log_concs, cls_ids, max_len=MAX_LEN):
        """Store sequences, concentrations, and classes."""
        self.token_ids = torch.tensor(
            [seq_to_ids(seq, max_len) for seq in seqs], dtype=torch.long
        )
        self.conc_norm = torch.tensor(log_concs, dtype=torch.float32).view(-1, 1)
        self.has_conc = torch.tensor(
            [not np.isnan(value) for value in log_concs], dtype=torch.bool
        )
        self.conc_norm = torch.nan_to_num(self.conc_norm, nan=0.0)
        self.class_ids = torch.tensor(cls_ids, dtype=torch.long)

    def __len__(self):
        """Return the dataset size."""
        return len(self.token_ids)

    def __getitem__(self, idx):
        """Return one dataset item."""
        return (
            self.token_ids[idx],
            self.conc_norm[idx],
            self.has_conc[idx],
            self.class_ids[idx],
        )

def _read_csv(path, has_label=False):
    """Read sequences and optional labels from a CSV file."""
    try:
        frame = pd.read_csv(path)
        frame.columns = frame.columns.str.strip()
        if "peptide_sequence" not in frame.columns:
            print(f"  [warn] {path}: no peptide_sequence column")
            return [], {}
        seqs = frame["peptide_sequence"].astype(str).tolist()
        log_conc_by_seq = {}
        if has_label and "conc_um" in frame.columns:
            log_concs = to_log_conc(frame["conc_um"].astype(float).values)
            log_conc_by_seq = {
                seq: float(log_conc)
                for seq, log_conc in zip(seqs, log_concs)
            }
        return seqs, log_conc_by_seq
    except FileNotFoundError:
        print(f"  [skip] {path} does not exist")
        return [], {}

def load_all_data():
    """Load and combine all peptide data files."""
    unlabeled_seqs, _ = _read_csv(DATA_U_ALL)
    labeled_seqs, labeled_log_conc = _read_csv(DATA_LABELED, has_label=True)
    hyd_seqs, _ = _read_csv(DATA_HYD)
    cat_seqs, _ = _read_csv(DATA_CAT)
    amp_seqs, _ = _read_csv(DATA_AMP)

    print(f"  [unlabeled.csv]  {len(unlabeled_seqs)}")
    print(f"  [labeled.csv]    {len(labeled_seqs)}")
    print(f"  [hyd]            {len(hyd_seqs)}")
    print(f"  [cat]            {len(cat_seqs)}")
    print(f"  [amp]            {len(amp_seqs)}")

    hyd_set = set(hyd_seqs)
    cat_set = set(cat_seqs)
    amp_set = set(amp_seqs)
    labeled_set = set(labeled_seqs)

    seqs, log_concs, cls_ids = [], [], []
    stats = {"labeled": 0, "hyd": 0, "cat": 0, "amp": 0, "unlabeled": 0}
    seen = set()
    n_too_long = 0

    def _too_long(seq):
        """Check whether a sequence is too long."""
        nonlocal n_too_long
        if len(seq) > MAX_LEN:
            n_too_long += 1
            return True
        return False

    for seq in unlabeled_seqs:
        if seq in seen or _too_long(seq):
            continue
        seen.add(seq)
        if seq in labeled_set:
            seqs.append(seq)
            log_concs.append(labeled_log_conc.get(seq, np.nan))
            cls_ids.append(CLASS_TO_IDX["labeled"])
            stats["labeled"] += 1
        elif seq in hyd_set:
            seqs.append(seq)
            log_concs.append(np.nan)
            cls_ids.append(CLASS_TO_IDX["hyd"])
            stats["hyd"] += 1
        elif seq in cat_set:
            seqs.append(seq)
            log_concs.append(np.nan)
            cls_ids.append(CLASS_TO_IDX["cat"])
            stats["cat"] += 1
        elif seq in amp_set:
            seqs.append(seq)
            log_concs.append(np.nan)
            cls_ids.append(CLASS_TO_IDX["amp"])
            stats["amp"] += 1
        else:
            seqs.append(seq)
            log_concs.append(np.nan)
            cls_ids.append(CLASS_TO_IDX["unlabeled"])
            stats["unlabeled"] += 1

    n_extra = 0
    for seq in labeled_seqs:
        if seq not in seen and not _too_long(seq):
            seen.add(seq)
            seqs.append(seq)
            log_concs.append(labeled_log_conc.get(seq, np.nan))
            cls_ids.append(CLASS_TO_IDX["labeled"])
            stats["labeled"] += 1
            n_extra += 1
    if n_extra > 0:
        print(
            f"""  [added] {n_extra} sequences from labeled.csv that are not in
            unlabeled.csv"""
        )
    if n_too_long > 0:
        print(
            f"""  [skip] {n_too_long} sequences longer than {MAX_LEN}, to avoid
            truncating a label off its sequence"""
        )

    print(f"  classes: {stats}, total {len(seqs)}")
    return (
        seqs,
        np.array(log_concs, dtype=np.float64),
        np.array(cls_ids, dtype=np.int64),
    )

def normalize_log_conc(log_concs):
    """Normalize log concentrations and return the statistics."""
    mask = ~np.isnan(log_concs)
    valid = log_concs[mask]
    y_mean, y_std = float(valid.mean()), float(valid.std() + 1e-8)
    normalized = np.where(mask, (log_concs - y_mean) / y_std, np.nan)
    return normalized, y_mean, y_std

def get_xt(sample):
    """Return x_t from a path sample."""
    if hasattr(sample, "x_t"):
        return sample.x_t
    return sample

def _group_conc_levels(values, counts, min_level_n, max_span):
    """Group neighboring concentration levels."""
    groups, current = [], []
    for value, count in zip(values, counts):
        if current:
            span = value - current[0][0]
            total = sum(item_count for _, item_count in current)
            if total >= min_level_n or span > max_span:
                groups.append(current)
                current = []
        current.append((value, count))
    if current:
        groups.append(current)
    return groups

def build_meta_tasks(log_concs_norm, cls_ids, y_mean, y_std,
                     n_support=20, n_query=70, min_level_n=MIN_LEVEL_N,
                     level_max_span=LEVEL_MAX_SPAN, probe_frac=0.15,
                     min_class_n=20, seed=42):
    """Build the meta-learning tasks and held-out probe."""
    rng = np.random.RandomState(seed)
    tasks, probe_indices, skipped = {}, [], []

    def split(indices):
        """Split indices into support, query, and probe sets."""
        indices = np.array(indices)
        rng.shuffle(indices)
        n_probe = (
            max(1, int(round(len(indices) * probe_frac)))
            if len(indices) >= 7
            else 0
        )
        probe_part = indices[:n_probe]
        rest = indices[n_probe:]
        n_sup = min(n_support, max(5, len(rest) // 3))
        n_qry = min(n_query, len(rest) - n_sup)
        return (
            rest[:n_sup].tolist(),
            rest[n_sup:n_sup + n_qry].tolist(),
            probe_part.tolist(),
            n_sup,
            n_qry,
        )

    labeled_idx = np.where(cls_ids == CLASS_TO_IDX["labeled"])[0]
    labels = log_concs_norm[labeled_idx]
    labeled_idx = labeled_idx[~np.isnan(labels)]
    values, counts = np.unique(
        np.round(log_concs_norm[labeled_idx], 6), return_counts=True
    )

    for group in _group_conc_levels(values, counts, min_level_n, level_max_span):
        weights = np.array([count for _, count in group], dtype=np.float64)
        center = float(
            (np.array([value for value, _ in group]) * weights).sum() / weights.sum()
        )
        group_values = np.round(np.array([value for value, _ in group]), 6)
        labeled_values = np.round(log_concs_norm[labeled_idx], 6)
        pool = np.concatenate(
            [labeled_idx[labeled_values == value] for value in group_values]
        )
        support_idx, query_idx, task_probe, n_sup, n_qry = split(pool)
        conc_um = float(from_log_conc(center * y_std + y_mean))
        name = f"conc{conc_um:.3g}uM"
        if n_sup < 5 or n_qry < 5:
            skipped.append((name, len(pool), n_sup, n_qry))
            continue
        tasks[name] = (
            support_idx,
            query_idx,
            {
                "cls": CLASS_TO_IDX["labeled"],
                "conc_center": center,
                "conc_um": conc_um,
                "n_levels": len(group),
                "probe": task_probe,
            },
        )
        probe_indices += task_probe

    for class_name in ["hyd", "cat", "amp", "unlabeled"]:
        pool = np.where(cls_ids == CLASS_TO_IDX[class_name])[0]
        if len(pool) < min_class_n:
            skipped.append((f"{class_name}_task", len(pool), 0, 0))
            continue
        support_idx, query_idx, task_probe, n_sup, n_qry = split(pool)
        if n_sup < 5 or n_qry < 5:
            skipped.append((f"{class_name}_task", len(pool), n_sup, n_qry))
            continue
        tasks[f"{class_name}_task"] = (
            support_idx,
            query_idx,
            {
                "cls": CLASS_TO_IDX[class_name],
                "conc_center": None,
                "conc_um": None,
                "n_levels": 0,
                "probe": task_probe,
            },
        )
        probe_indices += task_probe

    probe_indices = sorted(set(probe_indices))
    return tasks, probe_indices, skipped
