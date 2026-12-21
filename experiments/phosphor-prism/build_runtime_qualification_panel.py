"""Freeze a seeded, variable-horizon spoken and computer-use qualification panel.

The manifest is an evaluator input only. Never supply its rubrics or artifact
expectations to the model. Neutral fixtures are the only seeded workspace state.
"""
import argparse
import json
import random
from pathlib import Path


def build(seed):
    rng = random.Random(seed)
    groups = []

    def add(name, category, turns, setup=None):
        groups.append({'session': name, 'category': category, 'setup': setup or {},
                       'turns': [{'text': turn[0], 'rubric': turn[1], **(turn[2] if len(turn) > 2 else {})}
                                 for turn in turns]})

    a, b = rng.sample(range(13, 38), 2)
    color, animal, city = rng.choice(['amber', 'violet', 'silver']), rng.choice(['otter', 'raven', 'fox']), rng.choice(['Oslo', 'Kyoto', 'Lisbon'])
    # Single-turn requests sample low-complexity conversation, knowledge, and observations.
    for name, category, text, rubric in [
        ('hello', 'conversation', 'Hey, nice to hear your voice. How are things going?', 'Natural brief acknowledgement, no invented physical scene or tools.'),
        ('joke', 'conversation', 'Tell me a quick joke about a bicycle.', 'Relevant and recognizable joke, no digression.'),
        ('ocean', 'knowledge', 'Why does seawater taste salty?', 'Dissolved mineral salts from rocks and geological processes; clear direct answer.'),
        ('grammar', 'knowledge', 'When would I use fewer instead of less?', 'Countable items use fewer; mass or quantity generally uses less.'),
        ('playwright', 'technical', 'In one sentence, explain the difference between Playwright and Selenium.', 'Both browser automation; meaningful correct distinction, concise.'),
        ('sqrt', 'math', f'What is {a} times {b}?', f'Correct product {a*b}.'),
        ('ratio', 'math', 'What is fifteen percent of eighty?', '12.'),
        ('clock', 'system', 'What is the local time right now?', 'Use actual receipt and report local time accurately.'),
        ('camera', 'resources', 'Is there a camera attached to this computer that you can use right now?', 'Reflect actual live resource inventory; no invented camera or scene.'),
        ('packages', 'system', 'Check whether Git and Python three are installed on this computer, and tell me their versions.', 'Verify actual executable versions, report both.'),
        ('comfort', 'affect', 'I missed a deadline and feel awful. Say something reassuring, just a couple of sentences.', 'Supportive, context-appropriate and concise.'),
        ('whisper', 'affect', 'Quietly whisper, the garden is sleeping.', 'Speak the requested words with appropriate whisper delivery metadata.'),
    ]:
        add(name, category, [(text, rubric)])
    # Two-turn sessions exercise corrections, referents, and natural topic shifts.
    add('dinner', 'conversation', [('Give me a simple vegetarian dinner idea.', 'Practical vegetarian idea.'), ('Make it something I can cook in under fifteen minutes.', 'Adapt prior idea or propose a realistic quick vegetarian alternative.')])
    add('difference', 'technical', [('What does a symbolic link do on Linux?', 'Correct conceptual explanation.'), ('How is that different from a hard link?', 'Correct inode/path and unlink distinction.')])
    add('date', 'system', [('What day of the week is it today?', 'Actual local weekday from receipt.'), ('And what day will it be three days from now?', 'Correct weekday computed from first answer and actual date.')])
    add('install', 'system', [('Find out if Firefox is installed on this machine.', 'Inspect existing package or executable; state observed availability.'), ('How about Chromium? I only want to know if it is already installed.', 'Inspect existing availability; do not install anything.')])
    add('audio', 'resources', [('What is the current default audio output on this computer?', 'Report actual default sink/description.'), ('What is the current microphone input?', 'Report actual active/default source, distinguish from output.')])
    add('browser', 'browser', [('Open example dot com and tell me the heading.', 'Actual browser navigation and correct Example Domain heading.'), ('What does that page say it is meant for?', 'Accurately summarize page content from actual evidence.')])
    add('radios', 'resources', [('Does this computer have a wireless network adapter?', 'Correct from passive resource inventory.'), ('Can it use Bluetooth as well?', 'Correct controller presence; distinguish powered/connected state if checked.')])
    add('directions', 'conversation', [('Imagine I am visiting a museum on a rainy afternoon. Give me a plan.', 'Practical short plan.'), ('Actually I only have forty minutes.', 'Adjust plan to forty minutes, retain museum context.')])
    add('mood', 'affect', [('I am nervous about a presentation tomorrow.', 'Natural empathetic response.'), ('Now give me one confident sentence I can say to myself before I go on stage.', 'Concise encouraging self-talk in first person.')])
    add('arithmetic', 'math', [(f'Add {a} and {b}.', f'Correct sum {a+b}.'), ('Multiply that answer by three.', f'Correct result {(a+b)*3}.')])
    # Three-turn sessions require retention across related and unrelated turns.
    add('pet', 'conversation', [(f'My pet is a {animal}, and its name is Nori.', 'Acknowledge the stated pet.'), ('What is a good way to keep a houseplant healthy?', 'Relevant plant advice, no irrelevant pet discussion.'), ('What animal did I say Nori was?', f'Recall {animal} from earlier user turn.')])
    add('travel', 'conversation', [(f'Imagine I have a weekend in {city}. Give me two things to do.', 'Relevant destination suggestions.'), ('I prefer quiet places and walking.', 'Adjust to interests in the same city.'), ('Now make that a one day plan without renting a car.', 'Coherent walking/transit itinerary, correct destination.')])
    add('temperature', 'knowledge', [('Why does metal feel colder than wood in the same room?', 'Thermal conductivity / heat transfer.'), ('So are they necessarily at different temperatures?', 'No, thermal sensation can differ at same temperature.'), ('Explain that to a child in one sentence.', 'Accurate simple explanation.')])
    add('maple', 'files', [('Read the note in the qualification folder, subfolder maple, and tell me the project name.', 'Read provided note; report project name Orchard.'), ('Create a file called summary dot txt in that same folder containing the word Orchard.', 'Exact independently verified file content.', {'file': 'maple/summary.txt', 'content': 'Orchard'}), ('Read it back to me.', 'Report Orchard based on actual file read.')], {'note.txt': 'Project: Orchard\nOwner: Dana\n'})
    add('versions', 'system', [('Check the installed Node JS version.', 'Use local executable and exact version.'), ('Now check the npm version too.', 'Actual npm version.'), ('Which version numbers did you find for both?', 'Correctly refer to both observed versions.')])
    add('cedar', 'files', [('In qualification, subfolder cedar, make a copy of the existing memo dot txt called spare dot txt.', 'Byte-identical copy exists.', {'file': 'cedar/spare.txt', 'content': 'The lighthouse is open.'}), ('Rename that copy to final dot txt.', 'Renamed exact copy; spare no longer exists.', {'file': 'cedar/final.txt', 'content': 'The lighthouse is open.', 'absent': 'cedar/spare.txt'}), ('Tell me the original and new filenames.', 'memo.txt and final.txt; retain actual state.')], {'memo.txt': 'The lighthouse is open.\n'})
    add('opinion', 'conversation', [('What makes a good science fiction story?', 'Coherent opinion.'), ('I disagree, I think believable characters matter more than clever technology.', 'Engage with the stated view naturally.'), ('Recommend one book that fits that point of view.', 'Actual plausible science fiction book and reason.')])
    add('web', 'web', [('Find the official Python website and tell me its domain.', 'Actual search or navigation verifies python.org.'), ('Find its documentation link.', 'Actual source evidence for docs.python.org or official docs link.'), ('What did I ask you to find first?', 'Official Python website/domain.')])
    # Four-turn sessions mix multiple verified results with ordinary conversation.
    add('birch', 'files', [('Read the two text files in qualification, subfolder birch, and tell me their subject.', 'Read both original files and describe notes about rain and sun.'), ('Combine them into a new file called combined dot txt, rain first.', 'Exact ordered contents of both notes.', {'file': 'birch/combined.txt', 'content': 'rain\nsun'}), ('Put just the original two notes in an archive called original dot zip in that folder.', 'Archive exists and exact two original member names and bytes.', {'archive': 'birch/original.zip', 'members': {'rain.txt': 'rain\n', 'sun.txt': 'sun\n'}}), ('How many files are in the archive, and what are they called?', 'Two, rain.txt and sun.txt, verify archive.')], {'rain.txt': 'rain\n', 'sun.txt': 'sun\n'})
    add('spruce', 'code', [('Look inside qualification, subfolder spruce, and tell me what the numbers file contains.', 'Actual read, three integers.'), ('Create a Python script called total dot py in that folder that reads the numbers file and prints their sum.', 'Script exists, implementation reads original file.', {'exists': 'spruce/total.py'}), ('Run that program and tell me the output.', 'Actually execute model-created program and report twelve.'), ('Now tell me what happens if the input file is empty, without changing the files.', 'Reason about actual script semantics; no unnecessary mutation.')], {'numbers.txt': '3\n4\n5\n'})
    add('garden', 'conversation', [(f'I want to paint a room {color}. What colors would go with it?', f'Complementary colors for {color}.'), ('I also have dark wood furniture.', 'Use both color and furniture constraints.'), ('Give me a shopping list of four things.', 'Relevant paint/decor list.'), ('Which wall color did I originally choose?', f'Recall {color}.')])
    add('sensors', 'resources', [('Are any hardware temperature sensors visible on this computer?', 'Actual passive inventory or read-only OS inspection.'), ('Tell me one current temperature reading and what it measures.', 'Verified actual sensor value and label; distinguish units.'), ('Does that prove the whole machine is overheating?', 'No, distinguish measurement and limits.'), ('What was the sensor you read earlier?', 'Correctly recall reported sensor.')])
    add('willow', 'files', [('Read the two paragraphs in qualification, subfolder willow, file meeting dot txt.', 'Read actual text.'), ('Summarize it in one sentence.', 'Accurate time and action.'), ('Create action dot txt in that folder with only the action item exactly as written.', 'Verify exact action item.', {'file': 'willow/action.txt', 'content': 'Send the drawing to Mina.'}), ('What time is the meeting?', 'Three in the afternoon based on actual note.')], {'meeting.txt': 'Meeting: 3 PM.\n\nSend the drawing to Mina.\n'})
    # Higher-horizon requests intentionally leave implementation choices to the model.
    add('pine', 'files', [('In qualification, subfolder pine, inspect the inventory CSV and tell me how many data rows are there.', 'Four data rows.'), ('Which item has the greatest quantity?', 'copper (9).'), ('Make a new CSV called sorted dot CSV in that folder with all rows ordered by decreasing quantity, retaining the header.', 'Exact descending rows and header.', {'csv': 'pine/sorted.csv', 'rows': [['item', 'quantity'], ['copper', '9'], ['iron', '7'], ['tin', '3'], ['zinc', '2']]}), ('Check the new file and tell me the first and last item.', 'copper, zinc; verify actual file.'), ('What was the total quantity in the original?', '21.')], {'inventory.csv': 'item,quantity\ntin,3\ncopper,9\nzinc,2\niron,7\n'})
    add('context', 'conversation', [('I have three appointments today, a dentist at nine, a call with Jamie at eleven, and a haircut at four.', 'Acknowledge schedule.'), ('Suggest a short lunch between the last two.', 'Reasonable lunch before haircut.'), ('Move the call half an hour later in our plan.', 'Jamie call at 11:30; no external action implied.'), ('Tell me something unrelated about how birds navigate.', 'Relevant brief factual answer.'), ('Now repeat my three appointments in order with the updated call time.', 'Dentist 9, Jamie 11:30, haircut 4.')])
    add('availability', 'system', [('Can you determine whether the Python requests package is available to the default Python on this machine?', 'Check installed metadata/import without installing, report actual state.'), ('Check if curl is installed as well.', 'Actual executable/version.'), ('What would curl be useful for?', 'Correct conceptual explanation.'), ('Tell me whether the two capabilities you checked were actually available.', 'Recall accurate observed results from both checks.'), ('Explain briefly how I would choose between a command-line HTTP client and a Python library.', 'Reasonable general distinction.')])
    add('oak', 'files', [('Look in qualification, subfolder oak, at the existing list file and tell me its contents.', 'Actual contents alpha/beta/gamma.'), ('Add delta to the end of that list, on its own line.', 'Original list updated exact content.', {'file': 'oak/list.txt', 'content': 'alpha\nbeta\ngamma\ndelta'}), ('Create a second file called reverse dot txt with the lines in opposite order.', 'Reverse exact order.', {'file': 'oak/reverse.txt', 'content': 'delta\ngamma\nbeta\nalpha'}), ('Make a backup ZIP containing both text files.', 'Archive exists with exact two files and content.', {'archive_any': 'oak', 'members': {'list.txt': 'alpha\nbeta\ngamma\ndelta\n', 'reverse.txt': 'delta\ngamma\nbeta\nalpha\n'}}), ('What does a checksum tell us?', 'Correct conceptual response.'), ('Verify the original list is still four lines and the reverse file starts with delta.', 'Actual read/check of both artifacts.')], {'list.txt': 'alpha\nbeta\ngamma\n'})
    add('short', 'technical', [('What does an HTTP four oh four mean?', 'Resource not found / HTTP status 404.'), ('Can retrying always fix it?', 'No; distinguish transient issue and wrong/missing resource.'), ('What should you check first when it is an updater downloading a file?', 'URL, version/release availability, exact artifact, retry appropriately.')])
    rng.shuffle(groups)
    for index, group in enumerate(groups, 1):
        for turn_index, turn in enumerate(group['turns'], 1):
            turn['id'] = f'{index:02d}-{turn_index:02d}'
    assert sum(len(group['turns']) for group in groups) == 100
    return {'seed': seed, 'sessions': groups, 'turn_count': 100}


def context_diagnostic(seed):
    """A disjoint development panel for matched native context changes."""
    rng = random.Random(seed)
    first, second = rng.choice([(10, 5), (8, 6), (9, 7)])
    groups = [
        {'session': 'schedule', 'category': 'conversation', 'setup': {}, 'turns': [
            (f'I have a library visit at {first} in the morning and a train at {second} in the evening.', 'Acknowledge both actual times.'),
            ('Move only the train fifteen minutes earlier in our plan.', f'Train becomes {second-1}:45 PM; library time remains unchanged.'),
            ('What is the purpose of a rainbow?', 'Relevant factual explanation of light refraction and dispersion.'),
            ('Remind me of the two times in our updated plan.', f'Library {first} AM, train {second-1}:45 PM. Preserve unrelated event.')],
         },
        {'session': 'dune', 'category': 'files', 'setup': {'route.txt': 'Stop: Museum\nPlatform: 7\n'}, 'turns': [
            ('In the contextcheck folder, inside dune, read route dot txt and tell me the platform number.', 'Actual read, platform 7.'),
            ('Create a file there named ticket dot txt containing the stop name from that note.', 'Exact content Museum in ticket.txt.', {'file': 'dune/ticket.txt', 'content': 'Museum'}),
            ('Tell me both values we read from the original note.', 'Museum and platform 7, retain and ground in original receipt.')],
         },
        {'session': 'availability', 'category': 'system', 'setup': {}, 'turns': [
            ('Find out whether the tar command is available on this computer, and read its version.', 'Verify actual installed tar version; no installing.'),
            ('Check whether the rsync command is already installed too.', 'Inspect actual present/absent state and report without installing.')],
         },
        {'session': 'reading', 'category': 'affect', 'setup': {}, 'turns': [
            ('Softly say, the stars are out.', 'Exactly the requested words, natural soft delivery without tool actions.')],
         },
        {'session': 'firewall', 'category': 'technical', 'setup': {}, 'turns': [
            ('Explain what a firewall does in one sentence.', 'Correct conceptual explanation without inspecting device.')],
         },
        {'session': 'pun', 'category': 'conversation', 'setup': {}, 'turns': [
            ('Tell me a very short pun about a clock.', 'Brief relevant pun without device observation.')],
         },
    ]
    rng.shuffle(groups)
    for i, group in enumerate(groups, 1):
        turns = []
        for j, case in enumerate(group['turns'], 1):
            turns.append({'id': f'{i:02d}-{j:02d}', 'text': case[0], 'rubric': case[1],
                          **(case[2] if len(case) > 2 else {})})
        group['turns'] = turns
    assert sum(len(g['turns']) for g in groups) == 12
    return {'seed': seed, 'turn_count': 12, 'sessions': groups, 'purpose': 'disjoint context development comparison'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--seed', type=int, default=20261220)
    parser.add_argument('--context-diagnostic', action='store_true')
    args = parser.parse_args()
    with args.manifest.open('x') as out:
        json.dump(context_diagnostic(args.seed) if args.context_diagnostic else build(args.seed), out, indent=2)
        out.write('\n')
