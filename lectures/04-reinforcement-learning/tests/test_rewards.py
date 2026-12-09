from l04.rewards import Problem, addition_problems, correctness_reward, extract_answer


def test_the_final_answer_is_the_last_integer():
    assert extract_answer("Subtract the birth year: 2026-2020=6. Answer: 6") == 6
    assert extract_answer("3 plus 4 is 7 , not 8") == 8
    assert extract_answer("the temperature is -3") == -3
    assert extract_answer("no number here") is None


def test_a_dash_between_numbers_is_not_a_minus_sign():
    assert extract_answer("2026-2020") == 2020


def test_correctness_reward_is_binary_and_reads_only_the_final_answer():
    problem = Problem("what is 2 plus 3 ?", 5)
    assert correctness_reward("5", problem) == 1.0
    # Wrong reasoning, right answer: the verifier cannot tell (no token-level credit).
    assert correctness_reward("2 plus 3 is 6 , so 5", problem) == 1.0
    assert correctness_reward("6", problem) == 0.0
    assert correctness_reward("five", problem) == 0.0


def test_addition_problems_cover_every_pair_once():
    problems = addition_problems(3)
    assert len(problems) == 16
    assert len({p.question for p in problems}) == 16
    assert all(correctness_reward(str(p.answer), p) == 1.0 for p in problems)
