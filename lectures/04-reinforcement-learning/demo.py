"""Walk through Lecture 04 and print every intermediate result.

The script maps generation onto reinforcement learning, compares REINFORCE
with and without a baseline, shows what PPO's clipping, value-based
advantages and KL estimators compute, explains GRPO's length bias, and
then post-trains a tiny model on a verifiable addition task: SFT, GRPO,
and finally on-policy distillation of the GRPO model into a smaller
student.

Run it from the repository root::

    uv run python lectures/04-reinforcement-learning/demo.py
"""

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01-transformers"))  # for l02
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02-large-language-models"))  # l03
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03-llm-training"))  # reused: l03
sys.path.insert(0, str(Path(__file__).resolve().parent))

from l03.sft import pad_batch, render_chat, render_prompt
from l03.tiny_lm import TinyLM, Vocabulary, fit, generate
from l04.distillation import fit_gaussian, kl_divergence, on_policy_distillation_step
from l04.grpo import group_advantages, grpo_step, token_weights
from l04.policy_gradient import (
    estimator_variance,
    exact_policy_gradient,
    expected_reward,
    reinforce,
)
from l04.ppo import clipped_surrogate, clipped_surrogate_grad, gae, kl_estimate
from l04.rewards import Problem, addition_problems, correctness_reward, extract_answer

PROBLEMS = addition_problems(4)
GRPO_SETTINGS = dict(lr=0.1, group_size=8, max_new_tokens=3, num_updates=2, loss_type="dapo")


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n=== {title} ===")


def rl_formulation(vocab: Vocabulary) -> None:
    """Name the state, action, policy and reward of one generation step."""
    section("1. Generation as reinforcement learning")
    prompt = render_prompt([("user", PROBLEMS[7].question)], vocab)
    print(f"state  (prompt + prefix): {vocab.decode(prompt)}")
    print("action (next token)     : one of", len(vocab), "tokens")
    print("policy                  : the model's next-token distribution pi_theta")
    print("reward                  : given once, for the completed response")


def rewards() -> None:
    """Score responses with a verifier, which only reads the final answer."""
    section("2. Verifiable rewards")
    problem = Problem("the bear was born in 2020 . how old is it in 2026 ?", 6)
    for response in (
        "subtract the birth year : 2026-2020=6 . answer : 6",
        "the bear walks to 2026 , so 6",  # nonsense reasoning, right answer
        "answer : 7",
    ):
        reward = correctness_reward(response, problem)
        print(f"reward {reward:.0f}  (answer {extract_answer(response)}): {response}")
    print("The second response is rewarded like the first: no token-level credit.")


def policy_gradients() -> None:
    """Show how a baseline removes the variance of REINFORCE."""
    section("3. Policy gradients and baselines")
    logits, rewards = np.zeros(2), np.array([101.0, 100.0])
    print("two equally likely answers, rewards 101 (good) and 100 (bad)")
    print(f"exact gradient of the logits: {exact_policy_gradient(logits, rewards)}")
    for baseline in (0.0, 100.5):
        variance = estimator_variance(logits, rewards, baseline)[0]
        print(f"baseline {baseline:6.1f}: variance of a one-sample estimate {variance:8.2f}")

    rewards = np.array([100.0, 100.2, 101.0, 100.1])
    for use_baseline in (False, True):
        finals = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            theta, _ = reinforce(np.zeros(4), rewards, 50, 0.05, 4, rng, use_baseline)
            finals.append(expected_reward(theta, rewards))
        print(
            f"REINFORCE, baseline={use_baseline!s:5}: expected reward after 50 steps "
            f"{np.mean(finals):.3f} ± {np.std(finals):.3f} over 20 seeds"
        )


def ppo() -> None:
    """Tabulate the clipped objective, the lecture's advantages and the KL estimators."""
    section("4. PPO: clipping, advantages and the KL penalty")
    ratios = np.array([0.6, 0.8, 1.0, 1.2, 1.4])
    print("rho              " + "  ".join(f"{r:5.1f}" for r in ratios))
    for adv in (2.0, -2.0):
        objective = clipped_surrogate(ratios, adv)
        slope = clipped_surrogate_grad(ratios, adv) / ratios  # dJ/drho
        print(f"J(rho, A={adv:+.0f})     " + "  ".join(f"{j:5.1f}" for j in objective))
        print(f"dJ/drho (A={adv:+.0f})   " + "  ".join(f"{s:5.1f}" for s in slope))
    print("Zero slope = no incentive to move rho further in the direction A favours.")

    tokens = ["In", "the", "box", "."]
    values = np.array([0.5, 0.6, 0.7, 0.95])  # V before each token; reward 1 at the end
    advantages, _ = gae(np.array([0, 0, 0, 1.0]), values, lam=0.0)
    print("\nvalue model before each token, final reward 1:")
    for token, value, adv in zip(tokens, values, advantages, strict=True):
        print(f"  {token:4} V = {value:.2f}  advantage = {adv:+.2f}")

    rng = np.random.default_rng(0)
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.4, 0.2])
    exact = float(kl_divergence(np.log(p), np.log(q)))
    samples = rng.choice(3, size=2000, p=p)
    print(f"\nKL(pi || pi_ref) = {exact:.4f}; estimates from 2000 sampled tokens:")
    for kind in ("k1", "k2", "k3"):
        est = kl_estimate(np.log(p[samples]), np.log(q[samples]), kind)
        print(f"  {kind}: mean {est.mean():.4f}, std {est.std():.4f}, min {est.min():+.4f}")


def grpo_concepts() -> None:
    """Group-relative advantages (midterm IV.7 and IV.10) and the length bias."""
    section("5. GRPO: advantages from the group")
    for rewards in ([8.0, 10.0], [2.0, 4.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]):
        print(f"rewards {rewards} -> advantages {group_advantages(np.array(rewards)).round(3)}")
    lengths = np.array([10, 100])
    print("\nper-token weight of a 10-token and a 100-token response:")
    for loss_type in ("grpo", "dapo", "dr_grpo"):
        weights = token_weights(lengths, loss_type, max_len=128)
        print(f"  {loss_type:8} {weights.round(5)}  (ratio {weights[0] / weights[1]:.0f}x)")
    print("With GRPO a long wrong answer spreads its penalty thin: length grows.")


def build_vocabulary() -> Vocabulary:
    """Collect the words of the addition task."""
    return Vocabulary.build([p.question for p in PROBLEMS] + [str(n) for n in range(9)])


def make_reward(problem: Problem, vocab: Vocabulary):
    """Return the verifier of one problem: 1 for exactly the right number then ``[EOS]``."""
    eos = vocab.id("[EOS]")

    def reward(response: np.ndarray) -> float:
        if response[-1] != eos:
            return 0.0
        return correctness_reward(vocab.decode(response[:-1]), problem)

    return reward


def accuracy(model: TinyLM, vocab: Vocabulary, temperature: float = 0.0) -> float:
    """Return the fraction of the addition problems the model answers correctly."""
    rng, eos = np.random.default_rng(0), vocab.id("[EOS]")
    scores = []
    for problem in PROBLEMS:
        prompt = render_prompt([("user", problem.question)], vocab)
        response = generate(model, prompt, 3, rng, temperature, stop_id=eos)[len(prompt) :]
        scores.append(make_reward(problem, vocab)(np.array(response)))
    return float(np.mean(scores))


def supervised_finetuning(model: TinyLM, vocab: Vocabulary, steps: int) -> None:
    """Train briefly on worked answers, so that the model knows the format but is unsure."""
    rendered = [
        render_chat([("user", p.question), ("assistant", str(p.answer))], vocab) for p in PROBLEMS
    ]
    ids, mask = pad_batch([r[0] for r in rendered], [r[1] for r in rendered], vocab.pad_id)
    fit(model, ids, steps, 0.5, mask)


def report(name: str, model: TinyLM, vocab: Vocabulary) -> None:
    """Print greedy and sampled accuracy."""
    print(
        f"{name:28} accuracy: greedy {accuracy(model, vocab):.2f}, "
        f"sampled {accuracy(model, vocab, 1.0):.2f}"
    )


def train_with_grpo(vocab: Vocabulary) -> TinyLM:
    """Post-train an SFT model with GRPO against the verifier."""
    section("6. RLVR with GRPO on a tiny addition task")
    policy = TinyLM(len(vocab), context_size=5, d_embed=16, d_hidden=64, seed=0)
    supervised_finetuning(policy, vocab, steps=20)
    report("after SFT", policy, vocab)
    reference = copy.deepcopy(policy)
    eos, rng = vocab.id("[EOS]"), np.random.default_rng(0)
    tasks = [
        (render_prompt([("user", p.question)], vocab), make_reward(p, vocab)) for p in PROBLEMS
    ]
    recent = []
    for step in range(300):
        batch = [tasks[i] for i in rng.choice(len(tasks), 8, replace=False)]
        stats = grpo_step(policy, reference, batch, rng, **GRPO_SETTINGS, stop_id=eos)
        recent = [*recent[-19:], stats.mean_reward]
        if (step + 1) % 60 == 0:
            print(f"steps {step - 18:3}-{step + 1:3}: mean group reward {np.mean(recent):.2f}")
    report("after GRPO (teacher)", policy, vocab)
    return policy


def distillation(teacher: TinyLM, vocab: Vocabulary) -> None:
    """Show mode seeking, then distill the GRPO model into a smaller student on-policy."""
    section("7. On-policy distillation")
    support = np.arange(11.0)
    bimodal = np.log(np.exp(-((support - 2) ** 2)) + np.exp(-((support - 8) ** 2)))
    bimodal -= np.log(np.exp(bimodal).sum())
    grid = np.linspace(0, 10, 101), np.linspace(0.3, 5, 48)
    for direction in ("forward", "reverse"):
        mu, sigma = fit_gaussian(bimodal, support, direction, *grid)
        print(
            f"one Gaussian fit to modes at 2 and 8, {direction} KL: mu={mu:.1f} sigma={sigma:.1f}"
        )

    student = TinyLM(len(vocab), context_size=5, d_embed=8, d_hidden=24, seed=1)
    supervised_finetuning(student, vocab, steps=20)
    report("small student after SFT", student, vocab)
    rng, eos = np.random.default_rng(1), vocab.id("[EOS]")
    prompts = [render_prompt([("user", p.question)], vocab) for p in PROBLEMS]
    for step in range(150):
        batch = [prompts[i] for i in rng.choice(len(prompts), 8, replace=False)]
        loss = on_policy_distillation_step(
            student, teacher, batch, rng, lr=0.6, num_samples=4, max_new_tokens=3, stop_id=eos
        )
        if step % 50 == 0 or step == 149:
            print(f"step {step:3}: reverse KL to the teacher {loss:.3f}")
    report("student after OPD", student, vocab)
    print("The student learns the teacher's distribution: it can match the teacher, not beat it.")


def main() -> None:
    """Run every stage of the lecture."""
    vocab = build_vocabulary()
    rl_formulation(vocab)
    rewards()
    policy_gradients()
    ppo()
    grpo_concepts()
    teacher = train_with_grpo(vocab)
    distillation(teacher, vocab)


if __name__ == "__main__":
    main()
