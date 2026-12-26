"""A clear version may only fill in what the user's words point at."""

import pytest

from mnemosyne.utils.clear import changed_meaning, clear_problem


@pytest.mark.parametrize(("before", "quote", "clear"), [
    ("The roof leaks.", "I'm saving for a new one", "I'm saving for a new roof"),
    ("Do you swim?", "yes, twice a week", "I swim twice a week"),
    ("Do you smoke?", "no", "I do not smoke"),
    ("Do you smoke?", "no", "I don't smoke"),
    ("Is the wedding at the castle?", "no, they moved it to a barn", "they moved the wedding to a barn"),
    ("Did you end up seeing the physio?", "not yet, maybe next week", "I'm not seeing the physio yet, maybe next week"),
    ("Tea or coffee?", "the first one, no sugar", "tea, no sugar"),
    ("Would you like tea?", "yes please", "I would like tea"),
    ("The blue one is nice.", "It's the blue one. No wait, the green one.", "It's the green one"),
    ("The recital is near.", "It's on the 9th. No, the 10th.", "The recital is on the 10th"),
    ("My sister Kay has a boat.", "She keeps it in Bristol", "My sister Kay keeps her boat in Bristol"),
    ("I have a cat.", "is it allergic to milk?", "is my cat allergic to milk?"),
    ("My aunt met my old teacher Mr. Webb.", "She thinks he should retire", "My aunt thinks Mr. Webb should retire"),
    ("Mill Road or Park Street?", "the second one", "I want Park Street"),
    ("Cold Showers Fail", "she sent me this", "she sent me the article Cold Showers Fail"),
    ("I bought a kayak and a tent.", "It all leaks", "The kayak and the tent all leaks"),
    ("We adopted a dog called Pixel.", "shes terrified of rain", "Pixel is terrified of rain"),
    ("sam and tom went climbing.", "they fell", "sam and tom fell"),
    ("My aunt and Mr. Webb met.", "she left", "my aunt left"),
    ("Rob lives upstairs in Leeds.", "He’s deaf", "Rob is deaf"),
])
def test_filled_in(before, quote, clear):
    assert clear_problem(clear, quote, [before, quote]) is None


@pytest.mark.parametrize(("before", "quote", "clear", "problem"), [
    ("My flat is old.", "I want one", "I want a mansion", "a new word"),
    ("Park Street is loud.", "it's loud", "I want Park Street loud", "a new word"),
    ("Do you smoke?", "no", "I smoke", "a negation was added or lost"),
    ("My knee hurts.", "it doesn't bother me", "my knee does bother me", "a negation was added or lost"),
    ("Do you run?", "yes, a lot", "I don't run a lot", "a negation was added or lost"),
    ("The job is open.", "I might take it", "I take the job", "a condition or doubt was added or lost"),
    ("If it rains, I bike.", "I like it", "I like it if it rains", "a condition or doubt was added or lost"),
    ("The rent is due.", "it's $1,450 now", "the rent is due now", "a number is missing"),
    ("The rent was $1,200.", "it's $1,200. No, $1,450", "the rent is $1,200, $1,450", "a number that was taken back"),
    ("We have bikes.", "there's six of them", "there's bikes", "a number is missing"),
    ("My son reads.", "he hates horses", "my son reads", "a word is missing"),
    ("I smoke.", "I smoked it", "I smoke", "a word is missing"),
    ("I have a cat.", "is it ill?", "my cat is ill", "a question became a statement, or the other way round"),
    ("Mo and Ty paint.", "she sings", "Mo sings", "someone or something else could be meant"),
    ("My boss met my dentist.", "He told him", "My boss told my dentist", "someone or something else could be meant"),
    ("My uncle Pete and my uncle Raj fight.", "He owes me", "Pete owes me", "someone or something else could be meant"),
    ("I bought a kayak and a tent.", "It leaks", "The kayak leaks", "someone or something else could be meant"),
    ("sam and tom went climbing.", "he fell", "tom fell", "someone or something else could be meant"),
    ("sam, tom and lily went climbing.", "she fell", "sam fell", "someone or something else could be meant"),
    ("Choosing the Leeds job or the Hull job.", "it pays well", "the Hull job pays well",
     "someone or something else could be meant"),
    ("I bought a guitar. Then I bought an amp.", "It hums", "The amp hums",
     "someone or something else could be meant"),
    ("a van or a car.", "that is cheaper", "the van is cheaper", "someone or something else could be meant"),
    ("My sister Kay met Ty.", "she sings", "Ty sings", "someone or something else could be meant"),
])
def test_dropped(before, quote, clear, problem):
    assert clear_problem(clear, quote, [before, quote]) == problem


@pytest.mark.parametrize(("quote", "clear", "problem"), [
    ("Could you please find me a kayak?", "I want a kayak", None),
    ("Also, would you order it", "I want the kayak ordered", None),
    ("I like tea. Can you make some?", "I like tea and want some made", None),
    ("It could be the seal", "It is the seal", "a condition or doubt was added or lost"),
    ("I think you could fix it", "I want you to fix it", "a condition or doubt was added or lost"),
    ("Could you check if it leaks?", "I want the kayak checked", "a condition or doubt was added or lost"),
    ("Could you not order it?", "I want it ordered", "a negation was added or lost"),
])
def test_how_a_request_begins_is_no_doubt(quote, clear, problem):
    assert changed_meaning(clear, quote) == problem
