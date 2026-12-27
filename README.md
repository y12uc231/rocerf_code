# ROCERF · Robust counterfactual explanations

[**Towards Bridging the Gaps between the Right to Explanation and the Right to be Forgotten**](https://proceedings.mlr.press/v202/krishna23a.html)

Satyapriya Krishna, Jiaqi Ma and Himabindu Lakkaraju · ICML 2023

A model recommends a change that would turn a negative decision into a positive one. Later, a training record is deleted and the model is updated. Does the same change still work? ROCERF studies how to find recommendations that remain effective after such updates.

## Explore the experiments

| Question | Where to start |
| --- | --- |
| How is a counterfactual generated for a linear model? | [Linear experiment](src/generate_explanation_linear.py) |
| What changes for neural networks? | [Nonlinear experiment](src/generate_explanation_non_linear.py) and [model definitions](src/models.py) |
| Which baselines are included? | [RobustRecourse, CCHVAE and modified SCFE](src/recourse_methods.py) |
| Which data are available? | [Adult](Data_Sets/Adult/) · [COMPAS](Data_Sets/COMPAS/) · [German Credit](Data_Sets/German_Credit_Data/) |

## Inspect the models

To check the output shape without running an experiment, run this Python example from the repository root with PyTorch installed. Both networks return one score per row.

```python
import torch
from src.models import LR_Model, NN3_ModelSP

x = torch.zeros(4, 6)
for model in (LR_Model(6), NN3_ModelSP(6)):
    assert model(x).shape == (4, 1)
```

## Reproduction notes

The full experiments use paths relative to `src/`. The scripts take `--data_name` (`adult`, `compas` or `german`) and `--file_number` for the run identifier. The nonlinear script also contains a machine-specific project path.

This snapshot omits several modules used in the original runs, including `utils`, `ML_Models.data_loader` and `Recourse_Methods.Generative_Model.model`. The drivers also import `model` while the definitions here are in `models.py`. Those imports need to be resolved before the complete pipelines can run.

<details>
<summary>Paper abstract</summary>

The Right to Explanation and the Right to be Forgotten are two important principles outlined to regulate algorithmic decision making and data usage in real-world applications. While the right to explanation allows individuals to request an actionable explanation for an algorithmic decision, the right to be forgotten grants them the right to ask for their data to be deleted from all the databases and models of an organization. Intuitively, enforcing the right to be forgotten may trigger model updates which in turn invalidate previously provided explanations, thus violating the right to explanation. In this work, we investigate the technical implications arising due to the interference between the two aforementioned regulatory principles, and propose the first algorithmic framework to resolve the tension between them. To this end, we formulate a novel optimization problem to generate explanations that are robust to model updates due to the removal of training data instances by data deletion requests. We then derive an efficient approximation algorithm to handle the combinatorial complexity of this optimization problem. We theoretically demonstrate that our method generates explanations that are provably robust to worst-case data deletion requests with bounded costs in case of linear models and certain classes of non-linear models. Extensive experimentation with real-world datasets demonstrates the efficacy of the proposed framework.

</details>

## Citation

```bibtex
@inproceedings{Krishna2023TowardsBT,
  title={Towards Bridging the Gaps between the Right to Explanation and the Right to be Forgotten},
  author={Satyapriya Krishna and Jiaqi Ma and Himabindu Lakkaraju},
  booktitle={International Conference on Machine Learning},
  year={2023},
  url={https://proceedings.mlr.press/v202/krishna23a.html}
}
```
