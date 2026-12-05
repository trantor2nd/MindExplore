# 🤖 MindExplore+

### Towards Long-Horizon Vision-Language-Action Systems: Reasoning, Acting and Memory

MindExplore+ is a hierarchical embodied intelligence system for long-horizon vision-language-action tasks. It extends [MindExplore](https://github.com/trantor2nd/MindExplore) with a more efficient visual reasoning pipeline while preserving the original system design centered on **reasoning, acting, and memory**.

Rather than placing perception, planning, and control inside a single monolithic policy, MindExplore+ separates high-level reasoning from low-level action execution. A memory mechanism maintains long-horizon task context, while the newly introduced **Biview Token Optimization (BTO)** module reduces redundant visual computation during reasoning-model inference.


## ✨ Highlights

- **Hierarchical VLA architecture:** separates high-level task reasoning from fine-grained action generation.
- **Long-horizon reasoning:** decomposes complex instructions into executable meta-actions and continuously updates the plan from visual observations.
- **Generalizable action execution:** translates meta-actions into low-level robot trajectories through a dedicated action layer.
- **Memory-enhanced interaction:** maintains task progress and historical context across extended manipulation sequences.
- **Efficient visual reasoning:** introduces Biview Token Optimization to compress redundant visual tokens during inference without BTO-specific training.
- **Modular design:** reasoning, acting, memory, and token optimization can be studied and extended independently.

## 🧠 Method

MindExplore+ follows a hierarchical reasoning–acting loop, as illustrated in the overview below.

<p align="center">
  <img src="assets/mindexplore_plus_overview.png" alt="Overview of the MindExplore+ system, datasets, and task settings" width="100%">
</p>

### Reasoning Layer

The reasoning layer interprets the task instruction and current visual observation, tracks task progress, and predicts the next meta-action. This level handles semantic understanding, subtask decomposition, and recovery from changes in the environment.

### Action Layer

The action layer converts the selected meta-action into executable low-level controls. By separating task-level decisions from trajectory generation, MindExplore+ can reuse general reasoning capabilities while retaining precise visuomotor execution.

### Memory

Memory connects decisions across time. It records completed subtasks, relevant observations, and interaction history so that the system can reason consistently over long horizons instead of treating every frame as an isolated decision.

### Biview Token Optimization

BTO improves the efficiency of the reasoning layer by compressing visual tokens during inference. BTO is an inference-time module and does not require additional training.

## 📁 Repository Structure

```text
MindExplore+/
├── Reasoning_Layer/            # High-level visual-language reasoning
├── Action_Layer/               # Low-level action generation
├── BTO/
│   ├── bto/
│   │   ├── core.py             # Two-stage token compression
│   │   └── qwen2vl_inference.py
│   ├── examples/
│   │   └── qwen2vl_bto_infer.py
│   └── run_checkpoint_bto.sh
├── LICENSE
└── README.md
```

## 🛠️ Installation

```bash
git clone https://github.com/trantor2nd/MindExplore.git
cd MindExplore+

conda create -n mindexplore-plus python=3.10 -y
conda activate mindexplore-plus
```

Install the dependencies required by the reasoning and action layers according to their respective directories. For BTO-enabled Qwen2-VL inference:

```bash
cd BTO

pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[qwen2vl]"
```

## 📖 Citation

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{li2025towards,
  title={Towards long-horizon vision-language-action system: Reasoning, acting and memory},
  author={Li, Daixun and Zhang, Yusi and Cao, Mingxiang and Liu, Donglai and Xie, Weiying and Hui, Tianlin and Lin, Lunkai and Xie, Zhiqiang and Li, Yunsong},
  booktitle={2025 IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={6839--6848},
  year={2025},
  organization={IEEE}
}
```

</details>
