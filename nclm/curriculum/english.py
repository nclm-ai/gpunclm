"""Original, staged English-learning starter corpus for NCLM Stage B v0.6.

The material is intentionally short and transparent. It is a curriculum seed,
not a substitute for a large, reviewed language-learning dataset.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CurriculumStage:
    number: int
    title: str
    goal: str
    topics: tuple[str, ...]


ENGLISH_STAGES: tuple[CurriculumStage, ...] = (
    CurriculumStage(1, "Alphabet and letter awareness", "Recognize the 26 English letters in uppercase and lowercase forms.", ("A-Z", "uppercase and lowercase", "letter names", "common example words")),
    CurriculumStage(2, "Letter patterns and early spelling", "Notice common spelling patterns without assuming that every letter has only one sound.", ("short words", "consonant blends", "common letter pairs", "syllables", "word families")),
    CurriculumStage(3, "Everyday vocabulary", "Build a starter vocabulary and understand words in simple contexts.", ("people", "places", "objects", "actions", "describing words", "time and numbers")),
    CurriculumStage(4, "Words into simple sentences", "Read and form clear sentences with basic word order and punctuation.", ("subject and verb", "word order", "capital letters", "full stops", "questions")),
    CurriculumStage(5, "Grammar foundations", "Use basic parts of speech and common grammar patterns.", ("nouns", "pronouns", "verbs", "adjectives", "articles", "plurals", "tense", "prepositions", "negation")),
    CurriculumStage(6, "Reading and comprehension", "Read short passages and identify facts, sequence, and meaning.", ("short passages", "who/what/where/when questions", "sequence", "simple inference")),
    CurriculumStage(7, "Questions, answers and conversation", "Understand and produce simple everyday exchanges.", ("greetings", "introductions", "requests", "directions", "polite replies")),
    CurriculumStage(8, "Integrated language use and short writing", "Combine vocabulary, sentences, reading, and conversation in short tasks.", ("paragraphs", "summaries", "messages", "descriptions", "review")),
)


@dataclass(frozen=True)
class CurriculumDocument:
    document_id: str
    stage: int
    lesson_id: str
    title: str
    objective: str
    split: str
    text: str


def _document(stage: int, lesson_id: str, title: str, objective: str, text: str,
              split: str = "train") -> CurriculumDocument:
    return CurriculumDocument(
        document_id=f"english-s{stage}-{lesson_id}-{split}",
        stage=stage,
        lesson_id=lesson_id,
        title=title,
        objective=objective,
        split=split,
        text=text.strip() + "\n",
    )


def _curriculum_documents() -> tuple[CurriculumDocument, ...]:
    documents: list[CurriculumDocument] = []

    # Stage 1: each letter is represented in the training split.
    examples = {
        "A": ("apple", "ant", "The apple is red."),
        "B": ("ball", "book", "The ball is big."),
        "C": ("cat", "cup", "The cat can sit."),
        "D": ("dog", "door", "The dog can run."),
        "E": ("egg", "engine", "I eat an egg."),
        "F": ("fish", "farm", "The fish can swim."),
        "G": ("goat", "girl", "The goat is near the gate."),
        "H": ("hat", "home", "The hat is here."),
        "I": ("ink", "insect", "The insect is small."),
        "J": ("jam", "jump", "I can jump."),
        "K": ("kite", "key", "The kite is in the sky."),
        "L": ("lamp", "leaf", "The leaf is green."),
        "M": ("map", "moon", "The moon is bright."),
        "N": ("nose", "nest", "The bird has a nest."),
        "O": ("orange", "open", "The orange is sweet."),
        "P": ("pen", "plant", "The plant needs water."),
        "Q": ("queen", "quiet", "The room is quiet."),
        "R": ("rain", "road", "Rain falls on the road."),
        "S": ("sun", "star", "The sun is warm."),
        "T": ("tree", "table", "The tree is tall."),
        "U": ("umbrella", "under", "The bag is under the table."),
        "V": ("van", "village", "The van is near the village."),
        "W": ("water", "window", "I drink water."),
        "X": ("box", "six", "There are six books in the box."),
        "Y": ("yellow", "yes", "The yellow bus is here."),
        "Z": ("zebra", "zero", "The zebra has stripes."),
    }
    for letter, (word_one, word_two, sentence) in examples.items():
        lower = letter.lower()
        documents.append(_document(
            1, f"letter-{lower}", f"The letter {letter}",
            f"Recognize uppercase {letter}, lowercase {lower}, and example words.",
            f"English letter lesson. The letter {letter} has uppercase form {letter} and lowercase form {lower}. "
            f"The letter name is {letter}. Read the forms: {letter}, {lower}. "
            f"Example words: {word_one} and {word_two}. {sentence} "
            "A written letter is a character. A word is made from letters. "
            "The English alphabet has twenty-six letters, from A to Z. "
            "A letter can appear at the beginning, middle, or end of a word. "
            "English spelling is not always a simple one-letter, one-sound system."
        ))
    documents.extend([
        _document(1, "alphabet-order", "Alphabet order", "Read the alphabet from A to Z.",
                  "The English alphabet has twenty-six letters. The order is A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z. The first letter is A. The last letter is Z. A comes before B. C comes after B. Read the letters slowly and carefully."),
        _document(1, "letter-review", "Letter review", "Connect capital letters, small letters, and familiar words.",
                  "Review the alphabet. A and a are two forms of the same letter. B and b are two forms of the same letter. Match each capital letter with its small letter. Find the first letter in apple, book, cat, and dog. The first letter in apple is a. The first letter in book is b. Letters join together to make words."),
        _document(1, "alphabet-check", "Alphabet check", "Identify letters in a new order.",
                  "Look at these letters: M, a, T, b, Z, c. Some are capital letters and some are small letters. M matches m. T matches t. Z matches z. Say the alphabet from A to Z. Then say it from Z to A. Point to a letter and name one word that begins with it."),
    ])

    # Stage 2: spelling patterns and syllables.
    stage_two = [
        ("short-vowels", "Short word patterns", "Notice a common consonant-vowel-consonant pattern.",
         "Some short English words have a consonant, a vowel, and a consonant. Examples are cat, map, sit, pin, hot, dog, cup, and sun. In cat, the letters are c, a, and t. In sun, the letters are s, u, and n. These examples help us notice spelling patterns. A spelling pattern does not describe every English word."),
        ("word-families", "Word families", "Compare words that share an ending pattern.",
         "Words can share a spelling ending. The words cat, hat, and mat share the letters a and t at the end. The words pin, win, and fin share the ending in. The words hop, mop, and top share the ending op. Read each word. Notice what stays the same and what changes."),
        ("blends", "Consonant blends", "Read two consonant letters together in a word.",
         "A consonant blend has two or more consonant letters next to each other. Examples include bl in black, st in stop, tr in tree, and gr in green. In a blend, each letter can still be heard in the spoken word. Read the words slowly, then read them at a normal speed."),
        ("letter-pairs", "Common letter pairs", "Recognize frequent two-letter spelling patterns.",
         "Some English words use two letters together for a common spelling pattern. The letters s and h appear together in ship and fish. The letters c and h appear together in chair and lunch. The letters t and h appear together in thin and this. The sound and spelling relationship can change across words, so learn patterns with examples."),
        ("syllables", "Syllables", "Notice beats in spoken words.",
         "A syllable is a beat in a spoken word. Cat has one syllable. Table has two syllables: ta-ble. Banana has three syllables: ba-na-na. Clap once for each syllable as you say a word. Syllables help us break longer words into smaller parts."),
        ("endings", "Common word endings", "Notice common endings in familiar words.",
         "The ending s can make a noun plural, as in book and books. The ending ed appears in many past-tense verbs, as in help and helped. The ending ing appears in words such as reading and walking. English spelling has exceptions, so these are useful patterns rather than rules without exceptions."),
        ("spelling-practice", "Spelling practice", "Connect letters, sounds, and written words.",
         "Read the word first. Then look at each letter. Spell the word cat: c, a, t. Spell the word ship: s, h, i, p. Spell the word plant: p, l, a, n, t. Write each word, cover it, and try to write it again. Check the letters in the same order."),
    ]
    for lesson_id, title, objective, text in stage_two:
        documents.append(_document(2, lesson_id, title, objective, text))
    documents.extend([
        _document(2, "patterns-review", "Spelling pattern review", "Review short words, blends, and syllables.",
                  "Review these spelling examples: cat, sun, black, stop, ship, chair, table, and banana. Cat has one syllable. Table has two syllables. Black begins with the blend bl. Ship has the letter pair sh. Read each word and describe one pattern you notice."),
        _document(2, "patterns-check", "Spelling pattern check", "Apply a spelling pattern to examples not used in the lesson.",
                  "Read the words flag, drum, lunch, sunset, and picnic. Flag begins with fl. Drum begins with dr. Lunch contains ch. Sunset has two familiar parts, sun and set. Picnic has two syllables. Notice the written patterns and read every word as a whole."),
    ])

    # Stage 3: everyday vocabulary grouped by meaning.
    vocabulary = [
        ("people", "People and family", "Understand words for people.",
         "People words include child, adult, friend, parent, mother, father, sister, brother, teacher, and student. A friend is a person you know and like. A teacher helps students learn. A student learns. My friend is kind. The teacher is in the classroom."),
        ("places", "Places", "Understand common place words.",
         "A home is a place where people live. A school is a place where students learn. A shop is a place where people buy things. A library is a place where people read or borrow books. A park is an open place for people to walk and play. The child goes to school."),
        ("objects", "Everyday objects", "Name common things.",
         "A book has pages. A pen is used for writing. A cup can hold water. A chair is used for sitting. A door opens and closes. A phone helps people communicate. The book is on the table. The cup is near the chair."),
        ("actions", "Action words", "Recognize common verbs.",
         "Action words are often called verbs. Read, write, walk, run, eat, drink, sleep, speak, listen, and play are common verbs. I read a book. We walk to school. The child drinks water. They play after class. A verb can tell what a person or thing does."),
        ("describing", "Describing words", "Use adjectives to describe nouns.",
         "Words such as big, small, tall, short, warm, cold, happy, sad, clean, and slow describe people or things. These are adjectives. The big tree is tall. The water is cold. The happy child smiles. An adjective gives more information about a noun."),
        ("time", "Time words", "Understand basic words about time.",
         "Today means this day. Yesterday means the day before today. Tomorrow means the day after today. Morning is the early part of the day. Afternoon is after the middle of the day. Evening is later in the day. Night is the dark part of the day. I read in the morning."),
        ("numbers", "Numbers and quantity", "Read common numbers and quantity words.",
         "One, two, three, four, and five are number words. A pair means two things. Many means a large number. Few means a small number. All means the whole group. There are three books on the desk. I have one pen and two pencils."),
        ("food", "Food and drink", "Name familiar food and drink words.",
         "Rice, bread, fruit, vegetables, eggs, milk, and water are common food or drink words. An apple is a fruit. Carrots are vegetables. Water is a drink. I eat rice and vegetables. She drinks water. Food and drink help people live and grow."),
        ("directions", "Position and direction words", "Understand basic location words.",
         "In means inside. On means touching the top of something. Under means below. Beside means next to. Behind means at the back of. Between means in the middle of two things. The pen is on the book. The bag is under the chair. The shop is beside the school."),
    ]
    for lesson_id, title, objective, text in vocabulary:
        documents.append(_document(3, lesson_id, title, objective, text))
    documents.extend([
        _document(3, "vocabulary-review", "Vocabulary review", "Use familiar words in short context sentences.",
                  "A student walks to school in the morning. The student carries a book and a pen. A teacher opens the classroom door. At lunch, the student eats rice and fruit and drinks water. These sentences use words for people, places, objects, actions, time, and food."),
        _document(3, "vocabulary-check", "Vocabulary check", "Choose the meaning of familiar words from context.",
                  "A library is a place for books and reading. A chair is an object for sitting. To listen means to pay attention to sound. Cold describes a low temperature. Tomorrow is the day after today. Read each sentence and use the nearby words to understand the meaning."),
    ])

    # Stage 4: sentence construction.
    sentence_lessons = [
        ("sentence", "What is a sentence?", "Identify a complete simple sentence.",
         "A sentence is a group of words that expresses a complete idea. A simple sentence often has a subject and a verb. The bird flies. The subject is the bird. The verb is flies. This sentence gives a complete idea. A group of words without a complete idea may be a sentence fragment."),
        ("word-order", "Basic word order", "Use a clear subject-verb-object pattern.",
         "A common English sentence order is subject, verb, and object. The child reads a book. The child is the subject. Reads is the verb. A book is the object. The subject tells who or what the sentence is about. The verb tells the action. The object can receive the action."),
        ("capitalization", "Capital letters", "Use capitals at the start of sentences and for names.",
         "Begin a sentence with a capital letter. Write: The dog is small. The first letter T is capital. Use capital letters for names of people and places, such as Maya and Colombo. Do not write every word with a capital letter. A capital letter helps show where a sentence or name begins."),
        ("punctuation", "Full stops and commas", "Use basic punctuation marks.",
         "A full stop ends a statement. Example: I like reading. A question mark ends a direct question. Example: Where is the book? A comma can separate items in a list. Example: I have a pen, a book, and a bag. Punctuation helps readers understand how sentences are organized."),
        ("questions", "Making questions", "Recognize and form simple questions.",
         "A question asks for information. What is your name? Where do you live? When does class begin? Yes-or-no questions can begin with do, does, is, or are. Do you like books? Is the room clean? End a written question with a question mark."),
        ("joining", "Joining ideas", "Join short ideas with common conjunctions.",
         "The words and, but, and because can connect ideas. I have a pen and a book. The bag is small but strong. I stayed inside because it was raining. A joining word shows how two parts of an idea are connected. Use a sentence that is clear and complete."),
        ("sentence-review", "Sentence review", "Write and check a short sentence.",
         "Read this sentence: My sister reads a story at home. It begins with a capital letter and ends with a full stop. My sister is the subject. Reads is the verb. A story is the object. At home tells where. A good sentence uses words in an order that readers can understand."),
    ]
    for lesson_id, title, objective, text in sentence_lessons:
        documents.append(_document(4, lesson_id, title, objective, text))
    documents.extend([
        _document(4, "sentence-validation", "Sentence practice review", "Check sentence order and punctuation.",
                  "The teacher writes a word on the board. This is a statement, so it ends with a full stop. What does the teacher write? This is a question, so it ends with a question mark. A sentence starts with a capital letter. Read each sentence and check its first and last marks."),
        _document(4, "sentence-test", "Sentence practice challenge", "Understand a short paragraph made from simple sentences.",
                  "My name is Ravi. I live near a school. Every morning, I walk to class. I carry a blue bag and two books. Do I enjoy reading? Yes, I do. This short paragraph uses statements, a question, names, and a list."),
    ])

    # Stage 5: grammar foundations.
    grammar = [
        ("nouns", "Nouns", "Identify names of people, places, things, and ideas.",
         "A noun names a person, place, thing, or idea. Teacher names a person. School names a place. Table names a thing. Kindness names an idea. Nouns can be singular or plural. The student has a book. The students have books."),
        ("pronouns", "Pronouns", "Use common pronouns to refer to people or things.",
         "A pronoun can take the place of a noun. I, you, he, she, it, we, and they are common subject pronouns. Maya is a student. She reads a book. The dog is small. It runs fast. My brother and I are here. We are ready."),
        ("verbs", "Verbs", "Recognize action and being verbs.",
         "A verb tells an action or a state. Run, read, write, eat, and speak are action verbs. Am, is, and are are forms of the verb be. I read every day. She is happy. They are students. A sentence usually needs a verb to express a complete idea."),
        ("adjectives", "Adjectives", "Use adjectives to describe nouns.",
         "An adjective describes a noun. A red ball. A quiet room. A friendly teacher. A tall tree. The adjective gives extra information about the noun. In the sentence The small cat sleeps, small describes cat. Adjectives often appear before the noun they describe."),
        ("articles", "Articles a, an, and the", "Use basic English articles in simple examples.",
         "A and an are indefinite articles. Use a before a consonant sound, as in a book. Use an before a vowel sound, as in an egg. The is a definite article and points to a particular person or thing. The book on the desk is mine. Article use has additional patterns in English."),
        ("plurals", "Singular and plural nouns", "Compare one item with more than one item.",
         "A singular noun names one person or thing. A plural noun names more than one. Many nouns add s: book becomes books, and pen becomes pens. Some nouns change in other ways: child becomes children. I have one apple. They have three apples. Learn common irregular plural forms as separate examples."),
        ("present", "Present tense", "Use simple present forms for habits and facts.",
         "The simple present can describe habits and facts. I walk to school. We read books. They play outside. With he, she, or it, many verbs add s: She walks to school. He reads a book. The sun rises in the morning. Some verbs have irregular forms."),
        ("past", "Past tense", "Recognize simple past actions.",
         "The simple past describes an action that happened before now. Many regular verbs add ed: walk becomes walked, and help becomes helped. Yesterday, I walked home. She opened the door. Some common verbs are irregular: go becomes went, and eat becomes ate. Learn irregular forms in context."),
        ("prepositions", "Prepositions", "Use common words to describe place and time.",
         "A preposition can show place or time. The book is on the table. The cat is under the chair. The school is near my home. We meet at noon. I read in the evening. In, on, at, under, near, and between are common prepositions."),
        ("negatives", "Negative sentences", "Make simple negative statements.",
         "A negative sentence says that something is not true or does not happen. With be, write I am not tired. She is not at home. With many present-tense verbs, use do not or does not: I do not run. He does not drive. The short forms are do not to don't and does not to doesn't."),
        ("agreement", "Subject and verb agreement", "Match common present-tense verbs with their subjects.",
         "In the simple present, the verb form often changes with the subject. I work. You work. We work. They work. He works. She works. It works. The subject and verb should agree. The students read. The student reads. Check the subject before choosing the verb form."),
        ("grammar-review", "Grammar review", "Combine basic grammar patterns.",
         "Maya is a student. She has two books. The books are on the table. Yesterday, she read one book. Today, she reads the other book. Her brother does not read now. He is outside. This paragraph uses nouns, pronouns, verbs, articles, plurals, prepositions, and present and past tense."),
    ]
    for lesson_id, title, objective, text in grammar:
        documents.append(_document(5, lesson_id, title, objective, text))
    documents.extend([
        _document(5, "grammar-validation", "Grammar review in context", "Identify grammar patterns in a short text.",
                  "The children are in the garden. They play with a small ball. Their teacher watches them. Yesterday, the children played inside because it rained. Today, the weather is warm. The paragraph includes plural nouns, pronouns, present tense, past tense, and adjectives."),
        _document(5, "grammar-test", "Grammar application", "Read a fresh example using basic grammar.",
                  "A bird sits on a branch. It sings in the morning. Two children listen to the bird. They do not make a loud noise. Yesterday, the bird was near the window. Today, it is in the tree. Notice the nouns, pronouns, verbs, and time words."),
    ])

    # Stage 6: comprehension passages with explicit questions and answers.
    reading = [
        ("morning", "A Morning Walk", "Read a short event and answer factual questions.",
         "A Morning Walk. Lina wakes up early. She drinks a glass of water and eats breakfast. Then she walks to the park with her brother. They see three birds near a tree. After the walk, they go home. Questions: Who wakes up early? Answer: Lina wakes up early. Where do Lina and her brother walk? Answer: They walk to the park. What do they see? Answer: They see three birds near a tree."),
        ("library", "At the Library", "Find people, place, action, and sequence in a passage.",
         "At the Library. Amir goes to the library on Saturday. He returns one book and chooses another book about animals. The librarian helps him find a quiet place to read. Amir reads for thirty minutes. Then he takes the book home. Questions: Where does Amir go? Answer: He goes to the library. What kind of book does he choose? Answer: He chooses a book about animals. What happens first? Answer: He returns one book."),
        ("rainy-day", "A Rainy Day", "Understand a simple cause and sequence.",
         "A Rainy Day. Dark clouds cover the sky. Rain begins in the afternoon. Nila closes the windows and brings the clothes inside. She cannot play in the garden, so she reads a story. When the rain stops, she sees a rainbow. Questions: When does the rain begin? Answer: It begins in the afternoon. Why does Nila bring the clothes inside? Answer: She brings them inside because it is raining. What does she see after the rain? Answer: She sees a rainbow."),
    ]
    for lesson_id, title, objective, text in reading:
        documents.append(_document(6, lesson_id, title, objective, text))
    documents.extend([
        _document(6, "reading-validation", "The Helpful Neighbor", "Answer who, what, and why questions from a new passage.",
                  "The Helpful Neighbor. A box falls from Mr. Silva's bicycle. Anu sees the box on the road. She calls Mr. Silva and helps him pick it up. The box contains vegetables from the market. Mr. Silva thanks Anu. Questions: Who sees the box? Answer: Anu sees the box. Where does the box fall? Answer: It falls on the road. Why does Mr. Silva thank Anu? Answer: She helps him pick up the box."),
        _document(6, "reading-test", "The School Garden", "Read a new passage and identify details and sequence.",
                  "The School Garden. On Monday, the students plant seeds behind their classroom. They water the soil every morning. After several days, small green leaves appear. The teacher asks the class to record what they see. Questions: Where do the students plant seeds? Answer: Behind their classroom. When do they water the soil? Answer: Every morning. What appears after several days? Answer: Small green leaves appear."),
    ])

    # Stage 7: short everyday conversations.
    conversations = [
        ("greeting", "Greeting someone", "Understand a polite greeting and response.",
         "Conversation. A: Good morning. B: Good morning. How are you? A: I am fine, thank you. How are you? B: I am well. A: Have a good day. B: Thank you. You too. A greeting starts a friendly conversation. A polite reply shows respect."),
        ("introduction", "Introducing yourself", "Give and ask for basic personal information.",
         "Conversation. A: Hello. My name is Sara. What is your name? B: My name is Ravi. Nice to meet you. A: Nice to meet you too. Where do you live? B: I live near the town centre. A: What do you do? B: I am a student. This conversation uses names, a greeting, and simple questions."),
        ("request", "Making a polite request", "Ask for help using polite language.",
         "Conversation. A: Excuse me. Could you help me, please? B: Of course. What do you need? A: Could you show me the library? B: Yes. It is beside the school office. A: Thank you for your help. B: You are welcome. Please and thank you are useful polite expressions."),
        ("shopping", "At a shop", "Ask about an item and respond politely.",
         "Conversation. A: Good afternoon. Do you have a notebook? B: Yes, we do. A: How much is it? B: It is two hundred rupees. A: I will take one, please. B: Here you are. A: Thank you. B: Thank you. Have a nice day. The conversation includes a greeting, a question, a request, and a polite closing."),
        ("directions", "Asking for directions", "Ask where a place is and understand a simple direction.",
         "Conversation. A: Excuse me. Where is the bus stop? B: Walk straight and turn left at the shop. The bus stop is beside the bank. A: Is it far? B: No. It is a short walk. A: Thank you. B: You are welcome. Direction words help people explain where a place is."),
        ("conversation-review", "Conversation review", "Follow the structure of a short exchange.",
         "A simple conversation can have a greeting, a question, an answer, and a polite closing. Listen or read carefully. Notice who speaks first. Find the question. Find the answer. Then write a new answer using your own words. Keep each reply clear and related to the question."),
    ]
    for lesson_id, title, objective, text in conversations:
        documents.append(_document(7, lesson_id, title, objective, text))
    documents.extend([
        _document(7, "conversation-validation", "A conversation at school", "Understand a short school-related exchange.",
                  "Conversation. A: Hello, Mina. Are you ready for class? B: Yes, I have my book and pen. A: What lesson do we have first? B: We have English first. A: Thank you. Let us go to the classroom. B: All right. See you there. The speakers greet each other, ask a question, and share information."),
        _document(7, "conversation-test", "A conversation at a station", "Understand a travel-related exchange.",
                  "Conversation. A: Excuse me. Does this bus go to the town centre? B: Yes, it does. A: Where can I buy a ticket? B: You can buy one near the entrance. A: Thank you for your help. B: You are welcome. The speakers ask for information and give a polite response."),
    ])

    # Stage 8: combine skills in short writing tasks.
    integrated = [
        ("paragraph", "A short paragraph", "Read and write a connected group of sentences.",
         "A paragraph is a group of sentences about one main topic. My School Day. I wake up early every morning. I eat breakfast and get ready for school. I walk to class with my friend. We learn English, science, and mathematics. I enjoy reading with my class. The sentences are about one topic: a school day."),
        ("message", "Writing a short message", "Write a clear message with a purpose.",
         "A short message should be clear and polite. Example message: Hello, Maya. I cannot come to the library today. Can we meet tomorrow afternoon? Please let me know. Thank you, Ravi. This message has a greeting, information, a question, and a closing. Use capital letters and punctuation."),
        ("description", "Describing a place", "Combine nouns, adjectives, and location words.",
         "My Favorite Place. My favorite place is the small park near my home. It has tall trees and a clean path. Children play on the grass. Birds sit in the trees. I visit the park with my family on Sunday. The park is quiet in the morning. This description uses nouns, adjectives, verbs, and prepositions."),
        ("summary", "Writing a simple summary", "Retell the main idea without copying every detail.",
         "A summary gives the main points of a text in fewer words. Read the passage. Find the main person or topic. Find the important action. Leave out small details that are not needed. Use your own clear sentences. A summary should keep the original meaning and should not add facts that the passage does not give."),
        ("final-review", "English foundations review", "Combine letters, words, grammar, reading, and conversation.",
         "English learning begins with letters and words. Letters form words. Words form sentences. Grammar helps show how words work together. Reading helps us understand written ideas. Conversation helps us exchange information with other people. Writing helps us express our ideas. Practise each skill regularly and review earlier lessons as you learn new ones."),
    ]
    for lesson_id, title, objective, text in integrated:
        documents.append(_document(8, lesson_id, title, objective, text))
    documents.extend([
        _document(8, "integrated-validation", "Integrated practice", "Combine reading, grammar, and a written response.",
                  "Read the paragraph. Nimal visits his grandmother on Sunday. They make lunch together. After lunch, Nimal reads a story to her. They talk about the story and look at the pictures. Questions: When does Nimal visit? Answer: He visits on Sunday. What do they do after lunch? Answer: Nimal reads a story to his grandmother. Write one polite sentence inviting a friend to read with you."),
        _document(8, "integrated-test", "Independent English practice", "Apply the foundations to a new short text.",
                  "Read the note. Dear Leena, The class trip is on Friday. Please bring a water bottle and a notebook. We will meet at the school gate at eight in the morning. Thank you, Teacher. Questions: When is the trip? Answer: It is on Friday. What should Leena bring? Answer: A water bottle and a notebook. Where will the class meet? Answer: At the school gate."),
    ])

    # Reserve one distinct document per stage for validation and one for test.
    # The 26 individual letter lessons remain in training so every letter is
    # introduced before the held-out review material is evaluated.
    validation_lessons = {
        (1, "letter-review"), (2, "patterns-review"),
        (3, "vocabulary-review"), (4, "sentence-validation"),
        (5, "grammar-validation"), (6, "reading-validation"),
        (7, "conversation-validation"), (8, "integrated-validation"),
    }
    test_lessons = {
        (1, "alphabet-check"), (2, "patterns-check"),
        (3, "vocabulary-check"), (4, "sentence-test"),
        (5, "grammar-test"), (6, "reading-test"),
        (7, "conversation-test"), (8, "integrated-test"),
    }
    split_documents: list[CurriculumDocument] = []
    for item in documents:
        split = (
            "validation" if (item.stage, item.lesson_id) in validation_lessons
            else "test" if (item.stage, item.lesson_id) in test_lessons
            else "train"
        )
        split_documents.append(replace(
            item,
            split=split,
            document_id=f"english-s{item.stage}-{item.lesson_id}-{split}",
        ))
    return tuple(split_documents)


_CURRICULUM_DOCUMENTS = _curriculum_documents()


def curriculum_summary() -> dict[str, Any]:
    """Return the stable curriculum outline and built-in corpus counts."""
    split_counts = {"train": 0, "validation": 0, "test": 0}
    stage_counts = {str(stage.number): {"train": 0, "validation": 0, "test": 0} for stage in ENGLISH_STAGES}
    for document in _CURRICULUM_DOCUMENTS:
        split_counts[document.split] += 1
        stage_counts[str(document.stage)][document.split] += 1
    return {
        "curriculum_id": "nclm_english_foundations_v0_6",
        "title": "NCLM English Foundations Curriculum",
        "stage_count": len(ENGLISH_STAGES),
        "document_count": len(_CURRICULUM_DOCUMENTS),
        "documents_by_split": split_counts,
        "documents_by_stage_and_split": stage_counts,
        "stages": [
            {
                "number": stage.number,
                "title": stage.title,
                "goal": stage.goal,
                "topics": list(stage.topics),
            }
            for stage in ENGLISH_STAGES
        ],
        "limitations": [
            "This is an original starter corpus, not a complete English course.",
            "The active tokenizer represents UTF-8 bytes; it does not provide a dedicated phoneme or pronunciation model.",
            "The current model learns next-token patterns; it does not receive explicit supervised grading for every concept.",
            "Audio, speech recognition, and spoken pronunciation are not implemented in this milestone.",
        ],
    }


def build_english_curriculum(output_dir: str | Path) -> dict[str, Any]:
    """Write the original English curriculum corpus and provenance manifest.

    The output directory may be regenerated safely. Only files named by the
    generated manifest plus curriculum.json are written; unrelated files are
    not deleted.
    """
    destination = Path(output_dir).expanduser()
    texts_dir = destination / "texts"
    texts_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []

    for document in _CURRICULUM_DOCUMENTS:
        relative_text_path = Path("texts") / document.split / f"{document.document_id}.txt"
        target = destination / relative_text_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document.text, encoding="utf-8", newline="\n")
        stage = ENGLISH_STAGES[document.stage - 1]
        manifest_rows.append({
            "document_id": document.document_id,
            "text_file": relative_text_path.as_posix(),
            "split": document.split,
            "source_group": f"nclm-english-s{document.stage}-{document.split}-{document.lesson_id}",
            "source": "NCLM original English foundations curriculum",
            "license": "MIT",
            "permission_basis": "original project-authored curriculum material",
            "curriculum_stage": document.stage,
            "curriculum_stage_title": stage.title,
            "lesson_id": document.lesson_id,
            "lesson_title": document.title,
            "learning_objective": document.objective,
        })

    manifest_path = destination / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in manifest_rows),
        encoding="utf-8",
        newline="\n",
    )
    summary = curriculum_summary()
    summary["manifest"] = "manifest.jsonl"
    summary_path = destination / "curriculum.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    summary["output_dir"] = str(destination.resolve())
    summary["manifest_path"] = str(manifest_path.resolve())
    return summary


__all__ = ["ENGLISH_STAGES", "build_english_curriculum", "curriculum_summary"]
