import os
import operator
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
from lxt.explicit.core import Composite
import lxt.explicit.functional as lf
import lxt.explicit.modules as lm
import lxt.explicit.rules as rules

import open_clip
import open_clip.transformer


#####################
### LRP Composite ###
#####################

# must be traced because of the functions, e.g. operator.add!
attnlrp = Composite({
        nn.MultiheadAttention: lm.MultiheadAttention_CP,
        # order matters! lm.LinearInProjection is inside lm.MultiheadAttention_CP
        lm.LinearInProjection: rules.EpsilonRule,
        lm.LinearOutProjection: rules.EpsilonRule,
        open_clip.transformer.LayerNorm: lm.LayerNormEpsilon,
        nn.GELU: rules.IdentityRule,
        
        operator.add: lf.add2,
        operator.matmul: lf.matmul,
        F.normalize: lf.normalize,
    })


def pick_img_txt_features(out, batch_size=1):
    """Pick (image_features, text_features) from traced(image, text) output."""
    if isinstance(out, dict):
        for k_img in ["image_features", "img_features", "image_embeds", "image_embed"]:
            for k_txt in ["text_features", "txt_features", "text_embeds", "text_embed"]:
                if k_img in out and k_txt in out:
                    return out[k_img], out[k_txt]
        raise KeyError(f"Unrecognized dict keys: {list(out.keys())}")

    if not isinstance(out, (tuple, list)):
        raise TypeError(f"Unexpected output type: {type(out)}")

    tensors = [o for o in out if torch.is_tensor(o)]
    if len(tensors) < 2:
        raise ValueError("Need >=2 tensors in output to extract features.")

    two_d = [t for t in tensors if t.ndim == 2]
    if len(two_d) >= 2:
        img_candidates = [t for t in two_d if t.shape[0] == batch_size]
        if img_candidates:
            img_feat = img_candidates[0]
            txt_candidates = [t for t in two_d if (t is not img_feat) and (t.shape[0] != batch_size)]
            if txt_candidates:
                return img_feat, txt_candidates[0]
        return two_d[0], two_d[1]

    return tensors[0], tensors[1]


def build_prompt_set(concept):
    """Create several prompts per concept to stabilize CLIP scores."""
    return [
        f"a photo of a {concept}",
        f"a close-up photo of a {concept}",
        f"a centered photo of a {concept}",
    ]


def load_cifar10_example(dataset, class_name, class_offset=0):
    """Return the Nth example for a given CIFAR-10 class."""
    class_to_idx = {name: idx for idx, name in enumerate(dataset.classes)}
    if class_name not in class_to_idx:
        raise ValueError(
            f"Unknown CIFAR-10 class '{class_name}'. Available classes: {', '.join(dataset.classes)}"
        )

    target_idx = class_to_idx[class_name]
    matching_indices = [idx for idx, label in enumerate(dataset.targets) if label == target_idx]
    if class_offset < 0 or class_offset >= len(matching_indices):
        raise IndexError(
            f"class_offset={class_offset} is out of range for class '{class_name}' "
            f"with {len(matching_indices)} samples."
        )

    dataset_index = matching_indices[class_offset]
    pil_image, label = dataset[dataset_index]
    return pil_image, dataset_index, label


def heatmap_from_score(traced, image, text, score_fn):
    """
    Run a fresh forward+backward pass and return a positive-only heatmap in [0, 1].
    """
    x = image.clone().detach().requires_grad_(True)

    out = traced(x, text)
    img_feat, txt_feat = pick_img_txt_features(out, batch_size=x.shape[0])

    img_feat = img_feat / (img_feat.norm(dim=-1, keepdim=True) + 1e-12)
    txt_feat = txt_feat / (txt_feat.norm(dim=-1, keepdim=True) + 1e-12)
    logits = lf.matmul(img_feat, txt_feat.transpose(0, 1))

    traced.zero_grad(set_to_none=True)
    if x.grad is not None:
        x.grad.zero_()

    score = score_fn(logits)
    score.backward()

    heatmap = x.grad[0].sum(0)
    heatmap = torch.clamp(heatmap, min=0)
    heatmap = torch.clamp(heatmap, max=torch.quantile(heatmap, 0.995))
    heatmap = heatmap / (heatmap.max() + 1e-12)
    return heatmap.detach().cpu().numpy()

#####################
### Example Usage ###
#####################

if __name__ == "__main__":

    import argparse
    from torchvision.datasets import CIFAR10
    from zennit.composites import LayerMapComposite
    import zennit.rules as z_rules
    from zennit.image import imgify

    parser = argparse.ArgumentParser(
        description="Run contrastive CLRP on a CIFAR-10 sample with OpenCLIP."
    )
    parser.add_argument(
        "--dataset-root",
        default="data/cifar10",
        help="Directory where CIFAR-10 is stored or will be downloaded.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Use the training split instead of the test split.",
    )
    parser.add_argument(
        "--target-class",
        default="dog",
        help="CIFAR-10 class used to pick the image that will be explained.",
    )
    parser.add_argument(
        "--class-offset",
        type=int,
        default=0,
        help="Use the Nth sample within the selected CIFAR-10 class.",
    )
    parser.add_argument(
        "--positive-class",
        default=None,
        help="Text concept to explain positively. Defaults to --target-class.",
    )
    parser.add_argument(
        "--negative-class",
        default="cat",
        help="Text concept used as the contrastive negative prompt set.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/clip_contrastive",
        help="Directory where the heatmap grids are saved.",
    )
    parser.add_argument(
        "--download",
        dest="download",
        action="store_true",
        help="Download CIFAR-10 automatically if it is missing.",
    )
    parser.add_argument(
        "--no-download",
        dest="download",
        action="store_false",
        help="Fail instead of downloading CIFAR-10 when it is missing.",
    )
    parser.set_defaults(download=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load the model and the tokenizer
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-g-14", pretrained="laion2b_s34b_b88k"
    )
    model.eval()
    model = model.to(device)

    tokenizer = open_clip.get_tokenizer("ViT-g-14")

    dataset = CIFAR10(
        root=args.dataset_root,
        train=args.train,
        download=args.download,
    )
    pil_image, dataset_index, label = load_cifar10_example(
        dataset, args.target_class, class_offset=args.class_offset
    )
    positive_class = args.positive_class or args.target_class

    # CIFAR-10 has no human/person class, so use the prompt arguments to compare
    # any two concepts against the selected CIFAR sample.
    positive_prompts = build_prompt_set(positive_class)
    negative_prompts = build_prompt_set(args.negative_class)
    prompts = positive_prompts + negative_prompts
    text = tokenizer(prompts).to(device)
    image = preprocess(pil_image.convert("RGB")).unsqueeze(0).to(device)

    # trace the model with a dummy input
    # verbose=True prints all functions/layers found and replaced by LXT
    # you will see at the last entry that e.g. tensor.exp() is not supported by LXT. This is not a problem in our case,
    # because this function is not used in the backward pass and therefore does not need to be replaced.
    # (look into the open_clip.transformer module code!)
    x = torch.randn(1, 3, 224, 224, device=device)
    traced = attnlrp.register(model, dummy_inputs={"image": x, "text": text}, verbose=True)

    # for Vision Transformer, we must perform a grid search for the best gamma hyperparameters
    # in general, it is enough to concentrate on the Conv2d and MLP layers
    # for simplicity we just use a few values that can be evaluated by hand & looking at the heatmaps
    positive_ids = list(range(len(positive_prompts)))
    negative_ids = list(range(len(positive_prompts), len(prompts)))
    positive_heatmaps = []
    negative_heatmaps = []
    for conv_gamma, lin_gamma in itertools.product([0.1, 0.5, 100], [0, 0.01, 0.05, 0.1, 1]):

        print("Gamma Conv2d:", conv_gamma, "Gamma Linear:", lin_gamma)

        # we define rules for the Conv2d and Linear layers using 'Zennit'
        zennit_comp = LayerMapComposite([
                (nn.Conv2d, z_rules.Gamma(conv_gamma)),
                (nn.Linear, z_rules.Gamma(lin_gamma)),
            ])

        # register composite
        zennit_comp.register(traced)

        positive_heatmaps.append(
            heatmap_from_score(
                traced,
                image,
                text,
                lambda logits: logits[0, positive_ids].mean() - logits[0, negative_ids].mean(),
            )
        )
        negative_heatmaps.append(
            heatmap_from_score(
                traced,
                image,
                text,
                lambda logits: logits[0, negative_ids].mean() - logits[0, positive_ids].mean(),
            )
        )

        # zennit composites can be removed so that we can register a new one!
        zennit_comp.remove()

    os.makedirs(args.output_dir, exist_ok=True)
    positive_slug = positive_class.replace(" ", "_")
    negative_slug = args.negative_class.replace(" ", "_")
    red_cmap = "ffffff,ff0000"

    imgify(positive_heatmaps, vmin=0, vmax=1, grid=(3, 5), cmap=red_cmap).save(
        os.path.join(args.output_dir, f"{positive_slug}_vs_{negative_slug}_grid.png")
    )
    imgify(negative_heatmaps, vmin=0, vmax=1, grid=(3, 5), cmap=red_cmap).save(
        os.path.join(args.output_dir, f"{negative_slug}_vs_{positive_slug}_grid.png")
    )
    pil_image.save(
        os.path.join(args.output_dir, f"cifar10_{args.target_class}_{dataset_index}.png")
    )

    split_name = "train" if args.train else "test"
    print(
        f"Explained CIFAR-10 {split_name} sample #{dataset_index} "
        f"with label '{dataset.classes[label]}'."
    )
    print("Saved to:", args.output_dir)

