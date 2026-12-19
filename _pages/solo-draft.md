---
layout: post
title: "SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions"
date: 2026-12-09
permalink: /drafts/solo-ns0t0gz1ta/
nav: false
sitemap: false
noindex: true
description: Agents can learn with on-policy RL from recorded trajectories, without building or running an environment.
tags: rl agents llm
categories: research
related_posts: false
toc:
  sidebar: false
_styles: >
  .solo-byline { color: var(--global-text-color-light); margin-bottom: 1.75rem; line-height: 1.6; }
  .solo-byline .authors { color: var(--global-text-color); }
  .solo-tldr { border-left: 3px solid var(--global-theme-color); padding: 0.25rem 0 0.25rem 1rem; margin: 1.75rem 0 2rem; }
  .solo-tldr p { margin: 0; }
  figure.solo-fig { margin: 2rem 0 2.25rem; }
  figure.solo-fig img { width: 100%; height: auto; display: block; margin: 0 auto; background: #fff; border-radius: 4px; }
  figure.solo-fig.narrow img { max-width: 520px; }
  figure.solo-fig.medium img { max-width: 720px; }
  figure.solo-fig figcaption { font-size: 0.9rem; line-height: 1.5; color: var(--global-text-color-light); margin-top: 0.75rem; }
  figure.solo-fig figcaption b { color: var(--global-text-color); }
  table.solo-table { width: 100%; border-collapse: collapse; font-size: 0.92rem; margin: 0.5rem 0 0.25rem; font-variant-numeric: tabular-nums; }
  table.solo-table th, table.solo-table td { padding: 0.35rem 0.6rem; text-align: center; border: none; }
  table.solo-table th:first-child, table.solo-table td:first-child { text-align: left; }
  table.solo-table thead tr:first-child th { border-top: 1.5px solid var(--global-text-color); }
  table.solo-table thead tr:last-child th { border-bottom: 1px solid var(--global-divider-color); font-weight: 600; }
  table.solo-table tbody tr:last-child td { border-bottom: 1.5px solid var(--global-text-color); }
  table.solo-table tr.ours td { font-weight: 600; color: #0a8fd6; }
  table.solo-table tr.group td { border-top: 1px solid var(--global-divider-color); }
  table.solo-table .sub { font-weight: 400; font-size: 0.8rem; color: var(--global-text-color-light); }
---

<div class="solo-byline">
  <span class="authors"><b>Ethan Mendes</b>, Syrine Belakaria, Alan Ritter, Jennifer Neville, Jihoon Tack</span><br>
  Microsoft Research &middot; Georgia Institute of Technology<br>
  ~11 min read
</div>

<figure class="solo-fig">
  <img src="/assets/blog/solo/solo_title.gif" alt="SOLO replaces some actions and observations in an offline trajectory, asks the policy to reason about which steps were replaced, and rewards it when every prediction is right. Below, SOLO's gains on hard Sokoban puzzles, on Terminal-Bench 2.1 pass@3 across model sizes and families, and its speed relative to online RL.">
  <figcaption><b>SOLO learns on-policy rollouts from only offline trajectories.</b> Top: we corrupt an offline trajectory by swapping in plausible actions or observations, and the policy is rewarded for flagging every replacement in a single response. Bottom: SOLO generalizes to much harder Sokoban puzzles than behavior cloning (BC), improves Terminal-Bench 2.1 performance across model sizes and families, and reaches online RL's final accuracy 2.1&times; faster using only offline trajectories.</figcaption>
</figure>

<div class="solo-tldr">
  <p><b>TL;DR.</b> Online RL for LLM agents requires training environments, but these environments are expensive to develop and host. SOLO trains agents with on-policy RL on <em>recorded</em> trajectories instead. It turns each trajectory into a self-supervised task with a verifiable reward that can be optimized with any standard on-policy RL algorithm. Training with SOLO leads to improved downstream task performance.</p>
</div>

## The environment bottleneck

Much of the recent progress in LLM agents, from software engineering to computer use, follows the same recipe: build an RL environment that reflects the target task, then train the agent with online RL (e.g., GRPO) on its own rollouts.

Environment development and infrastructure rather than algorithmic development are now the most difficult part of model development, and they are expensive. Anthropic has reportedly discussed spending over \\$1 billion on RL environments in a single year, and many startups now build environments for frontier labs, with a high-fidelity replica of a single product like Slack reportedly costing around \\$300k.[^envcost] Tasks have to be verifiable, free of bugs, and robust to reward hacking, which gets harder as workflows become more realistic. Additionally, rewards are usually sparse, arriving only at the end of long multi-step rollouts, and large runs can require thousands of hosted sandboxes kept alive throughout training.

Meanwhile, recorded agent interactions are comparatively easy to collect, and they capture real workflows that are hard to simulate. In fact, many organizations already have large logs of agent behavior. However, the agent that produced these logs may differ from the one being trained, so the recorded actions are hard to use directly for RL. While behavior cloning tries to imitate them, it is off-policy and generalizes poorly.

So we asked: **can an agent learn on-policy from recorded experience, without building or running an environment?**

## Turning trajectories into self-supervised tasks

Self-supervised learning (SSL) builds training tasks from the data itself. SSL has been used extensively for pretraining LLMs. For example, BERT predicts the identity of masked tokens. By solving these tasks, the model learns structure that transfers downstream. SOLO applies the same idea to agent trajectories, choosing a task that requires reasoning about how the environment responds to actions.

<figure class="solo-fig">
  <img src="/assets/blog/solo/method.png" alt="SOLO method: an offline trajectory is corrupted by replacing some actions and observations; the policy reasons about the corrupted trajectory, labels each step as original or replaced, and is rewarded when every prediction is correct.">
  <figcaption><b>The SOLO task.</b> Some actions and observations in an offline trajectory are replaced. The policy reasons about the corrupted trajectory, labels every step as original or replaced, and is reinforced when all labels are correct.</figcaption>
</figure>

**Replacement detection.** Our task is inspired by ELECTRA,[^electra] which pretrains a language model to detect which tokens in a sentence were replaced. We take a recorded trajectory $$\tau = (p, a_0, o_1, \ldots, a_{T-1}, o_T)$$, where the prompt $$p$$ specifies the task. Then, independently with probability $$\alpha$$, replace each action and observation with a plausible alternative. The alternatives are drawn from other positions of the same trajectory, so they match its format and style. Every position then has a binary label corresponding to whether it is original or replaced. To solve the task, the policy has to reason about how actions play out in the environment.

**Reward.** The policy reads the corrupted trajectory, reasons, and labels every step as original or replaced in a single response. Let $$\hat{\mathbf{y}}$$ be the predicted labels and $$\mathbf{y}$$ the true ones. Because $$\mathbf{y}$$ is known by construction, computing the reward requires neither access to the environment nor an LLM judge:

$$
r_{\text{SSL}}(\hat{\mathbf{y}}, \mathbf{y}) = \mathbb{1}[\hat{\mathbf{y}} = \mathbf{y}].
$$

In practice, we also add a small format reward in some domains. Any on-policy RL algorithm can be used to optimize this reward.

A few properties follow from this design:

- **No teacher reasoning needed.** SOLO uses only actions and observations, so trajectories from humans or from proprietary models that hide their reasoning work as-is.
- **Single-step training.** Each task requires only a single textual response, so no long multi-step rollouts are required during training. Avoiding expensive multi-step rollouts reduces computational cost and simplifies training.
- **No extra data generation.** Replacements come from the trajectory itself, without additional LLM-generation, prompt-engineering, or filtering pipeline.

## Setup

We test SOLO in three domains whose offline trajectories come from varying sources:

<table class="solo-table" style="margin-bottom:1.5rem;">
  <thead>
    <tr><th>Domain</th><th>Training data (offline trajectories)</th><th>Evaluation</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Web navigation</b></td><td>Human demonstrations</td><td>Web shopping and navigation tasks</td></tr>
    <tr><td><b>Sokoban</b></td><td>Kimi K2.6</td><td>Harder unseen puzzles</td></tr>
    <tr><td><b>Terminal tasks</b></td><td>OpenAI o3 (reasoning hidden) and DeepSeek-V3.2</td><td>Terminal-Bench Lite and Terminal-Bench 2.1</td></tr>
  </tbody>
</table>

We compare against two offline baselines trained on the same trajectories: behavior cloning (BC), and BC with an auxiliary world-modeling objective (BC + WM). Unless noted, we train Qwen-3.5-9B with reasoning enabled.

## Results

### SOLO generalizes to harder tasks

On Sokoban, training puzzles have one or two boxes, and we test on puzzles with up to five. On the terminal benchmarks, we group tasks by their official difficulty labels.

<figure class="solo-fig">
  <img src="/assets/blog/solo/ood_difficulty.png" alt="Bar charts of pass@1 by difficulty on Sokoban, Terminal-Bench Lite, and Terminal-Bench 2.1 for Qwen-3.5-9B, BC, BC + WM, and SOLO.">
  <figcaption><b>SOLO generalizes to harder tasks.</b> pass@1 of Qwen-3.5-9B after each kind of training. SOLO is best at every difficulty level, and on Sokoban its lead over BC grows as puzzles get harder.</figcaption>
</figure>

We find that SOLO performs better than BC variants at every difficulty level. In fact on Sokoban, its lead over the best BC baseline grows from 23.3 points on medium puzzles to 37.0 points on very hard ones. This result indicates that through SOLO training the agent learns generalizable reasoning about environment dynamics and task structure.

### It transfers to new tasks and new environments

To further show SOLO's generalization capabilities, we test trained models on two scenarios: a new task in the same environment, and a new environment. For the new task, we built goal-conditioned WebShop navigation tasks, where the agent must reach a described page provided in-context instead of making a purchase. We also evaluate the WebShop-trained models on the unseen Terminal-Bench Lite task.

<table class="solo-table">
  <thead>
    <tr><th></th><th>Shopping<br><span class="sub">training task</span></th><th>Navigation<br><span class="sub">new task</span></th><th>Terminal-Bench Lite<br><span class="sub">new environment</span></th></tr>
    <tr><th>Qwen-3.5-9B trained on WebShop</th><th>pass@1</th><th>pass@1</th><th>pass@1</th></tr>
  </thead>
  <tbody>
    <tr><td>No training</td><td>25.5</td><td>56.6</td><td>26.4</td></tr>
    <tr><td>BC</td><td>45.9</td><td>0.0</td><td>1.0</td></tr>
    <tr><td>BC + WM</td><td><b>50.5</b></td><td>35.8</td><td>17.0</td></tr>
    <tr class="ours"><td>SOLO</td><td>40.5</td><td>66.8</td><td>28.7</td></tr>
  </tbody>
</table>
<p style="font-size:0.9rem;color:var(--global-text-color-light);margin-bottom:2rem;"><b style="color:var(--global-text-color)">The BC policy fits the training task but is brittle elsewhere.</b> SOLO is the only method that improves on both out-of-distribution evaluations.</p>

Unsurprisingly, the BC baselines fit the simple shopping task better, but BC drops to 0% on navigation and to 1% on terminal tasks. SOLO improves navigation from 56.6% to 66.8% and slightly improves terminal performance. That suggests that SOLO learns how the environment works, rather than merely imitating the recorded trajectories.

### It learns new domains without forgetting

Because SOLO is on-policy, it should forget less than supervised fine-tuning.[^rlrazor] To test this, we started from the SOLO model trained on terminal tasks and continued training on WebShop, either with SOLO or with BC.

<figure class="solo-fig narrow">
  <img src="/assets/blog/solo/two_domain.png" alt="Scatter plot of WebShop reward against Terminal-Bench Lite pass@1 for the base model, terminal SOLO, then WebShop SOLO or WebShop BC.">
  <figcaption><b>Learning a second domain.</b> Continuing training with SOLO improves web shopping performance while remaining performant on the terminal environment. Continuing with BC also improves web shopping performance, but sacrifices performance on the terminal environment.</figcaption>
</figure>

With SOLO, the WebShop reward rises from 60.4 to 69.4 while Terminal-Bench Lite stays nearly flat (34.6% to 33.0%). With BC, the terminal gains disappear, falling to 1.5%, well below the untrained model's 26.4%. This result indicates that SOLO could be used to continually learn new domains without catastrophic forgetting, potentially used in place of per-domain fine-tuning and subsequent model merging.

### It is a better starting point for online RL

Sometimes a verifiable environment *is* available. In that case SOLO can act as agentic pretraining before online RL. We ran the same online RL recipe from each starting model, on WebShop and on hard Sokoban puzzles.

<figure class="solo-fig">
  <img src="/assets/blog/solo/rl_init.png" alt="Bar charts of accuracy before and after online RL for each starting model on WebShop and Sokoban evaluations.">
  <figcaption><b>Online RL amplifies what SOLO learned.</b> SOLO + RL is best on five of six evaluations and close on the sixth.</figcaption>
</figure>

On Sokoban, SOLO + RL beats Qwen-3.5-9B + RL by up to 47.3 points, and SOLO *before* online RL already beats the base model *after* it at every difficulty. 
Additionally, online RL does not recover what BC lost out of distribution. BC stays at 0% on navigation. RL from SOLO also climbs faster, passing 75% Sokoban accuracy within 30 steps, while RL from the base model or from BC stays below 55% after 100.

### SOLO can learn faster than online RL

We also compared SOLO directly with online RL from the same base model on Sokoban, using the same optimizer and differing only in the task. Online RL plays the game and only receives terminal reward, while SOLO only solves puzzles built from recorded trajectories.

<figure class="solo-fig narrow">
  <img src="/assets/blog/solo/train_efficiency.png" alt="Sokoban accuracy against training time for online RL and SOLO.">
  <figcaption><b>SOLO vs. online RL on Sokoban.</b> SOLO reaches online RL's final accuracy (53.0% after 853 B200 hours) 2.1&times; faster, with no environment interaction.</figcaption>
</figure>

We believe that this result is due to Sokoban's long-horizon nature, where reward is scarce, making online RL slow to improve from a weak initial policy.
Additionally, each online RL rollout on Sokoban takes up to 32 steps and an order of magnitude more tokens per rollout, while each SOLO task is a single step.

### SOLO needs less supervision, and scales

SOLO matches or beats reasoning distillation, which fine-tunes on the teacher's full reasoning traces, without ever seeing those traces: 34.6% vs. 20.9% on Terminal-Bench Lite, and a tie at 75.3% on Sokoban (over all test puzzles, 1&ndash;5 boxes).

We also trained a larger model (Qwen-3.5-27B) and a model from a different family (gpt-oss-20B). On Terminal-Bench 2.1, SOLO improves both at pass@1, pass@3, and pass@5:

<table class="solo-table">
  <thead>
    <tr><th></th><th colspan="3">Terminal-Bench 2.1</th></tr>
    <tr><th>Model</th><th>pass@1</th><th>pass@3</th><th>pass@5</th></tr>
  </thead>
  <tbody>
    <tr><td>Qwen-3.5-27B</td><td>41.8</td><td>54.4</td><td>59.6</td></tr>
    <tr class="ours"><td>&nbsp;&nbsp;+ SOLO</td><td>46.7 <span class="sub">(+4.9)</span></td><td>59.7 <span class="sub">(+5.3)</span></td><td>62.9 <span class="sub">(+3.3)</span></td></tr>
    <tr class="group"><td>gpt-oss-20B</td><td>13.0</td><td>19.9</td><td>22.5</td></tr>
    <tr class="ours"><td>&nbsp;&nbsp;+ SOLO</td><td>15.5 <span class="sub">(+2.5)</span></td><td>24.4 <span class="sub">(+4.5)</span></td><td>28.1 <span class="sub">(+5.6)</span></td></tr>
  </tbody>
</table>
<p style="font-size:0.9rem;color:var(--global-text-color-light);margin-bottom:2rem;"><b style="color:var(--global-text-color)">SOLO's improvements scale to larger models and different model families.</b> Qwen-3.5-27B gains +4.9 points in pass@1, comparable to Qwen-3.5-9B (22.7% &rarr; 27.4%, +4.7). The gain also carries over to gpt-oss-20B, a mixture-of-experts model from a different family that starts much lower.</p>

### Evidence that SOLO learns how the environment works

If SOLO teaches the policy how its actions play out, the policy should reach its goal with fewer wasted actions. We compare the mean episode length of Qwen-3.5-9B after each kind of training.

<figure class="solo-fig medium">
  <img src="/assets/blog/solo/turns.png" alt="Bar charts of mean moves per Sokoban game and mean steps per Terminal-Bench 2.1 task for Qwen-3.5-9B, BC, BC + WM, and SOLO. SOLO is lowest on both.">
  <figcaption><b>SOLO solves tasks in fewer steps.</b> Mean moves per Sokoban game and steps per Terminal-Bench 2.1 task.</figcaption>
</figure>

On Sokoban, SOLO uses 46% fewer moves per game than the base model and 25&ndash;27% fewer than the BC baselines. On Terminal-Bench 2.1, SOLO uses 28% fewer steps than the base model, while BC and BC + WM more than double it (126% and 102% more steps).

Failed episodes tend to run longer, so part of this gap comes from SOLO's higher success rate. But the BC baselines take *more* steps than the untrained model on Terminal-Bench 2.1 while solving *fewer* tasks: imitating the recorded trajectories leads to longer, less effective interactions, while SOLO learns to act more efficiently. The self-supervised reward also tracks downstream performance during training (Pearson $$r = 0.92$$ on WebShop), another sign that learning to solve these tasks also improves how the policy acts in the real environment.


## Discussion

### Other self-supervised objectives

The ELECTRA-inspired replacement detection task we use for SOLO is one of a family of self-supervised tasks that could be built from a static trajectory dataset. We tried two other objectives on Sokoban. Specifically, the *jigsaw* objective shuffles the actions and observations in a trajectory, and the policy has to reason about and properly reorder them. On the other hand, we also tried *next observation prediction* where the policy is given an observation and a few actions and has to predict the observation they lead to. Both are trained the same way as SOLO, with an exact-match reward and the same RL setup.

<table class="solo-table" style="max-width:440px;margin-left:auto;margin-right:auto;">
  <thead>
    <tr><th>Self-supervised task</th><th>Easy Sokoban accuracy (%)</th></tr>
  </thead>
  <tbody>
    <tr><td>Jigsaw</td><td>47.5</td></tr>
    <tr><td>Next observation prediction</td><td>57.0</td></tr>
    <tr class="ours"><td>Replacement detection (SOLO)</td><td>89.3</td></tr>
  </tbody>
</table>
<p style="font-size:0.9rem;color:var(--global-text-color-light);margin-bottom:2rem;"><b style="color:var(--global-text-color)">Choice of self-supervised task.</b> All three tasks are built from the same Sokoban trajectories and evaluated on easy puzzles (1&ndash;2 boxes).</p>

Replacement detection worked best by a wide margin. It is also easier to verify across domains. Next observation prediction needs the predicted observation to match exactly, which is feasible for Sokoban boards but not for long terminal outputs, where an LLM would have to judge partial correctness. Replacement detection only needs a label for each step, which can be checked exactly in any domain.

More broadly, SOLO opens up a large space of objectives. Any task that can be built from a trajectory and checked automatically can be trained with on-policy RL in the same way. We believe there is much room for future work exploring this space of objectives and which ones work best in different domains and under different conditions (e.g., trajectory length and size of the action space).

### Looking forward: SOLO to directly learn from human interactions

Conventionally, conversational agents are trained with online RL against an LLM-based user simulator.[^usersim] However, real user behavior is hard to capture in a model-based simulator. Recent studies comparing LLM-based simulators with real users have found a large gap between how the two behave.[^simgap] Furthermore, it's unlikely that any future simulator will perfectly capture real user behavior, given the complexity and variability of human interaction.

Training against such imperfect simulators can lead to reward hacking, where the agent learns to exploit the simulator instead of helping real users. In contrast, SOLO learns directly from logged interactions, without a simulator.

In ongoing work, we explore whether SOLO can enable learning directly from real user interactions, bypassing the need to build or train against a user simulator. This could be especially useful for organizations that already log user interactions with their deployed agents.

[^envcost]: Maxwell Zeff. [Silicon Valley bets big on 'environments' to train AI agents](https://techcrunch.com/2025/09/16/silicon-valley-bets-big-on-environments-to-train-ai-agents/). TechCrunch, 2025 (reporting The Information); Jean-Stanislas Denain and Chris Barber. [An FAQ on reinforcement learning environments](https://epoch.ai/gradient-updates/state-of-rl-envs). Epoch AI, 2026.

[^electra]: Kevin Clark, Minh-Thang Luong, Quoc V. Le, and Christopher D. Manning. [ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555). ICLR 2020.

[^rlrazor]: Idan Shenfeld, Jyothish Pari, and Pulkit Agrawal. [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259). ICLR 2026.

[^usersim]: See, e.g., humans&. [Persimmon](https://persimmon.humansand.ai/blog). 2026.

[^simgap]: Shuhaib Mehri, Philippe Laban, Sumuk Shashidhar, Marwa Abdulhai, Sergey Levine, Michel Galley, and Dilek Hakkani-Tür. [Measuring and Mitigating the Distributional Gap Between Real and Simulated User Behaviors](https://arxiv.org/abs/2605.07847). NeurIPS 2026; and Xuhui Zhou, Weiwei Sun, Qianou Ma, Yiqing Xie, Jiarui Liu, Weihua Du, Sean Welleck, Yiming Yang, Graham Neubig, Sherry Tongshuang Wu, and Maarten Sap. [Mind the Sim2Real Gap in User Simulation for Agentic Tasks](https://arxiv.org/abs/2603.11245). COLM 2026.

## Takeaways

- **SOLO can overcome the environment bottleneck.** Turning recorded trajectories into self-supervised tasks provides a verifiable reward for policy improvement without building or running an environment.
- **Reasoning about dynamics generalizes better than imitation.** We find SOLO's largest gains are on harder tasks, new tasks, and new environments, exactly where behavior cloning breaks.
- **SOLO composes with online RL.** When an environment exists, SOLO can serve as a strong initialization for online RL, and in some settings (especially those with longer horizons and sparse rewards) can potentially learn more efficiently than online RL alone.

## Citation

```bibtex
@article{mendes2026solo,
  title  = {SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions},
  author = {Mendes, Ethan and Belakaria, Syrine and Ritter, Alan and
            Neville, Jennifer and Tack, Jihoon},
  year   = {2026}
}
```