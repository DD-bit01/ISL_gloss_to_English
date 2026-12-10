"""
Rule-Based ISL Gloss-to-English Translator  —  v2
==================================================
Handles:
  - Proper ISL SOV gloss sequences  (I SCHOOL GO)
  - English-mixed input             (I DID NOT ATE / I NOT EAT)
  - Tense: YESTERDAY / TODAY / TOMORROW / DID / WILL
  - Negation: NEG or NOT
  - WH-questions: WHERE / WHAT / WHO / WHEN / HOW
  - Stative sentences: SHE HAPPY / HE DOCTOR
  - Subject–verb agreement & conjugation
  - Article & preposition insertion
"""

# ---------------------------------------------------------------------------
# Vocabulary tables
# ---------------------------------------------------------------------------

# Base verb → {subject: present-tense conjugation}
VERB_CONJUGATIONS = {
    "GO":        {"I":"go",     "HE":"goes",    "SHE":"goes",    "YOU":"go",    "WE":"go",    "THEY":"go",    "IT":"goes",   "DEFAULT":"go"},
    "EAT":       {"I":"eat",    "HE":"eats",    "SHE":"eats",    "YOU":"eat",   "WE":"eat",   "THEY":"eat",   "IT":"eats",   "DEFAULT":"eat"},
    "READ":      {"I":"read",   "HE":"reads",   "SHE":"reads",   "YOU":"read",  "WE":"read",  "THEY":"read",  "IT":"reads",  "DEFAULT":"read"},
    "DRINK":     {"I":"drink",  "HE":"drinks",  "SHE":"drinks",  "YOU":"drink", "WE":"drink", "THEY":"drink", "IT":"drinks", "DEFAULT":"drink"},
    "PLAY":      {"I":"play",   "HE":"plays",   "SHE":"plays",   "YOU":"play",  "WE":"play",  "THEY":"play",  "IT":"plays",  "DEFAULT":"play"},
    "RUN":       {"I":"run",    "HE":"runs",    "SHE":"runs",    "YOU":"run",   "WE":"run",   "THEY":"run",   "IT":"runs",   "DEFAULT":"run"},
    "SING":      {"I":"sing",   "HE":"sings",   "SHE":"sings",   "YOU":"sing",  "WE":"sing",  "THEY":"sing",  "IT":"sings",  "DEFAULT":"sing"},
    "DANCE":     {"I":"dance",  "HE":"dances",  "SHE":"dances",  "YOU":"dance", "WE":"dance", "THEY":"dance", "IT":"dances", "DEFAULT":"dance"},
    "HELP":      {"I":"help",   "HE":"helps",   "SHE":"helps",   "YOU":"help",  "WE":"help",  "THEY":"help",  "IT":"helps",  "DEFAULT":"help"},
    "LEARN":     {"I":"learn",  "HE":"learns",  "SHE":"learns",  "YOU":"learn", "WE":"learn", "THEY":"learn", "IT":"learns", "DEFAULT":"learn"},
    "TEACH":     {"I":"teach",  "HE":"teaches", "SHE":"teaches", "YOU":"teach", "WE":"teach", "THEY":"teach", "IT":"teaches","DEFAULT":"teach"},
    "SLEEP":     {"I":"sleep",  "HE":"sleeps",  "SHE":"sleeps",  "YOU":"sleep", "WE":"sleep", "THEY":"sleep", "IT":"sleeps", "DEFAULT":"sleep"},
    "WORK":      {"I":"work",   "HE":"works",   "SHE":"works",   "YOU":"work",  "WE":"work",  "THEY":"work",  "IT":"works",  "DEFAULT":"work"},
    "COME":      {"I":"come",   "HE":"comes",   "SHE":"comes",   "YOU":"come",  "WE":"come",  "THEY":"come",  "IT":"comes",  "DEFAULT":"come"},
    "WALK":      {"I":"walk",   "HE":"walks",   "SHE":"walks",   "YOU":"walk",  "WE":"walk",  "THEY":"walk",  "IT":"walks",  "DEFAULT":"walk"},
    "STUDY":     {"I":"study",  "HE":"studies", "SHE":"studies", "YOU":"study", "WE":"study", "THEY":"study", "IT":"studies","DEFAULT":"study"},
    "LOVE":      {"I":"love",   "HE":"loves",   "SHE":"loves",   "YOU":"love",  "WE":"love",  "THEY":"love",  "IT":"loves",  "DEFAULT":"love"},
    "LIKE":      {"I":"like",   "HE":"likes",   "SHE":"likes",   "YOU":"like",  "WE":"like",  "THEY":"like",  "IT":"likes",  "DEFAULT":"like"},
    "KNOW":      {"I":"know",   "HE":"knows",   "SHE":"knows",   "YOU":"know",  "WE":"know",  "THEY":"know",  "IT":"knows",  "DEFAULT":"know"},
    "UNDERSTAND":{"I":"understand","HE":"understands","SHE":"understands","YOU":"understand","WE":"understand","THEY":"understand","IT":"understands","DEFAULT":"understand"},
    "LISTEN":    {"I":"listen", "HE":"listens", "SHE":"listens", "YOU":"listen","WE":"listen","THEY":"listen","IT":"listens","DEFAULT":"listen"},
    "WRITE":     {"I":"write",  "HE":"writes",  "SHE":"writes",  "YOU":"write", "WE":"write", "THEY":"write", "IT":"writes", "DEFAULT":"write"},
    "DRAW":      {"I":"draw",   "HE":"draws",   "SHE":"draws",   "YOU":"draw",  "WE":"draw",  "THEY":"draw",  "IT":"draws",  "DEFAULT":"draw"},
    "COUNT":     {"I":"count",  "HE":"counts",  "SHE":"counts",  "YOU":"count", "WE":"count", "THEY":"count", "IT":"counts", "DEFAULT":"count"},
    "PASS":      {"I":"pass",   "HE":"passes",  "SHE":"passes",  "YOU":"pass",  "WE":"pass",  "THEY":"pass",  "IT":"passes", "DEFAULT":"pass"},
    "WIN":       {"I":"win",    "HE":"wins",    "SHE":"wins",    "YOU":"win",   "WE":"win",   "THEY":"win",   "IT":"wins",   "DEFAULT":"win"},
    "ASK":       {"I":"ask",    "HE":"asks",    "SHE":"asks",    "YOU":"ask",   "WE":"ask",   "THEY":"ask",   "IT":"asks",   "DEFAULT":"ask"},
    "USE":       {"I":"use",    "HE":"uses",    "SHE":"uses",    "YOU":"use",   "WE":"use",   "THEY":"use",   "IT":"uses",   "DEFAULT":"use"},
    "CARRY":     {"I":"carry",  "HE":"carries", "SHE":"carries", "YOU":"carry", "WE":"carry", "THEY":"carry", "IT":"carries","DEFAULT":"carry"},
    "MAKE":      {"I":"make",   "HE":"makes",   "SHE":"makes",   "YOU":"make",  "WE":"make",  "THEY":"make",  "IT":"makes",  "DEFAULT":"make"},
    "COOK":      {"I":"cook",   "HE":"cooks",   "SHE":"cooks",   "YOU":"cook",  "WE":"cook",  "THEY":"cook",  "IT":"cooks",  "DEFAULT":"cook"},
    "WATCH":     {"I":"watch",  "HE":"watches", "SHE":"watches", "YOU":"watch", "WE":"watch", "THEY":"watch", "IT":"watches","DEFAULT":"watch"},
    "HAVE":      {"I":"have",   "HE":"has",     "SHE":"has",     "YOU":"have",  "WE":"have",  "THEY":"have",  "IT":"has",    "DEFAULT":"have"},
    "MEET":      {"I":"meet",   "HE":"meets",   "SHE":"meets",   "YOU":"meet",  "WE":"meet",  "THEY":"meet",  "IT":"meets",  "DEFAULT":"meet"},
    "SEE":       {"I":"see",    "HE":"sees",    "SHE":"sees",    "YOU":"see",   "WE":"see",   "THEY":"see",   "IT":"sees",   "DEFAULT":"see"},
    "GIVE":      {"I":"give",   "HE":"gives",   "SHE":"gives",   "YOU":"give",  "WE":"give",  "THEY":"give",  "IT":"gives",  "DEFAULT":"give"},
    "DO":        {"I":"do",     "HE":"does",    "SHE":"does",    "YOU":"do",    "WE":"do",    "THEY":"do",    "IT":"does",   "DEFAULT":"do"},
    "TAKE":      {"I":"take",   "HE":"takes",   "SHE":"takes",   "YOU":"take",  "WE":"take",  "THEY":"take",  "IT":"takes",  "DEFAULT":"take"},
    "BRING":     {"I":"bring",  "HE":"brings",  "SHE":"brings",  "YOU":"bring", "WE":"bring", "THEY":"bring", "IT":"brings", "DEFAULT":"bring"},
    "BUY":       {"I":"buy",    "HE":"buys",    "SHE":"buys",    "YOU":"buy",   "WE":"buy",   "THEY":"buy",   "IT":"buys",   "DEFAULT":"buy"},
    "OPEN":      {"I":"open",   "HE":"opens",   "SHE":"opens",   "YOU":"open",  "WE":"open",  "THEY":"open",  "IT":"opens",  "DEFAULT":"open"},
    "CLOSE":     {"I":"close",  "HE":"closes",  "SHE":"closes",  "YOU":"close", "WE":"close", "THEY":"close", "IT":"closes", "DEFAULT":"close"},
    "SPEAK":     {"I":"speak",  "HE":"speaks",  "SHE":"speaks",  "YOU":"speak", "WE":"speak", "THEY":"speak", "IT":"speaks", "DEFAULT":"speak"},
    "TALK":      {"I":"talk",   "HE":"talks",   "SHE":"talks",   "YOU":"talk",  "WE":"talk",  "THEY":"talk",  "IT":"talks",  "DEFAULT":"talk"},
    "THINK":     {"I":"think",  "HE":"thinks",  "SHE":"thinks",  "YOU":"think", "WE":"think", "THEY":"think", "IT":"thinks", "DEFAULT":"think"},
    "WANT":      {"I":"want",   "HE":"wants",   "SHE":"wants",   "YOU":"want",  "WE":"want",  "THEY":"want",  "IT":"wants",  "DEFAULT":"want"},
    "NEED":      {"I":"need",   "HE":"needs",   "SHE":"needs",   "YOU":"need",  "WE":"need",  "THEY":"need",  "IT":"needs",  "DEFAULT":"need"},
    "WAIT":      {"I":"wait",   "HE":"waits",   "SHE":"waits",   "YOU":"wait",  "WE":"wait",  "THEY":"wait",  "IT":"waits",  "DEFAULT":"wait"},
    "SHOW":      {"I":"show",   "HE":"shows",   "SHE":"shows",   "YOU":"show",  "WE":"show",  "THEY":"show",  "IT":"shows",  "DEFAULT":"show"},
    "CALL":      {"I":"call",   "HE":"calls",   "SHE":"calls",   "YOU":"call",  "WE":"call",  "THEY":"call",  "IT":"calls",  "DEFAULT":"call"},
    "LIVE":      {"I":"live",   "HE":"lives",   "SHE":"lives",   "YOU":"live",  "WE":"live",  "THEY":"live",  "IT":"lives",  "DEFAULT":"live"},
    "STAY":      {"I":"stay",   "HE":"stays",   "SHE":"stays",   "YOU":"stay",  "WE":"stay",  "THEY":"stay",  "IT":"stays",  "DEFAULT":"stay"},
    "DREAM":     {"I":"dream",  "HE":"dreams",  "SHE":"dreams",  "YOU":"dream", "WE":"dream", "THEY":"dream", "IT":"dreams", "DEFAULT":"dream"},
    "RAIN":      {"I":"rain",   "HE":"rains",   "SHE":"rains",   "YOU":"rain",  "WE":"rain",  "THEY":"rain",  "IT":"rains",  "DEFAULT":"rain"},
    "REPEAT":    {"I":"repeat", "HE":"repeats", "SHE":"repeats", "YOU":"repeat","WE":"repeat","THEY":"repeat","IT":"repeats","DEFAULT":"repeat"},
    "CALCULATE": {"I":"calculate","HE":"calculates","SHE":"calculates","YOU":"calculate","WE":"calculate","THEY":"calculate","IT":"calculates","DEFAULT":"calculate"},
    "COMPLETE":  {"I":"complete","HE":"completes","SHE":"completes","YOU":"complete","WE":"complete","THEY":"complete","IT":"completes","DEFAULT":"complete"},
    "CHECK":     {"I":"check",  "HE":"checks",  "SHE":"checks",  "YOU":"check", "WE":"check", "THEY":"check", "IT":"checks", "DEFAULT":"check"},
    "RAISE":     {"I":"raise",  "HE":"raises",  "SHE":"raises",  "YOU":"raise", "WE":"raise", "THEY":"raise", "IT":"raises", "DEFAULT":"raise"},
    "RECYCLE":   {"I":"recycle","HE":"recycles","SHE":"recycles","YOU":"recycle","WE":"recycle","THEY":"recycle","IT":"recycles","DEFAULT":"recycle"},
    "SUBMIT":    {"I":"submit", "HE":"submits", "SHE":"submits", "YOU":"submit","WE":"submit","THEY":"submit","IT":"submits","DEFAULT":"submit"},
    "SOLVE":     {"I":"solve",  "HE":"solves",  "SHE":"solves",  "YOU":"solve", "WE":"solve", "THEY":"solve", "IT":"solves", "DEFAULT":"solve"},
    "FOLLOW":    {"I":"follow", "HE":"follows", "SHE":"follows", "YOU":"follow","WE":"follow","THEY":"follow","IT":"follows","DEFAULT":"follow"},
    "PRACTICE":  {"I":"practice","HE":"practices","SHE":"practices","YOU":"practice","WE":"practice","THEY":"practice","IT":"practices","DEFAULT":"practice"},
    "START":     {"I":"start",  "HE":"starts",  "SHE":"starts",  "YOU":"start", "WE":"start", "THEY":"start", "IT":"starts", "DEFAULT":"start"},
    "END":       {"I":"end",    "HE":"ends",    "SHE":"ends",    "YOU":"end",   "WE":"end",   "THEY":"end",   "IT":"ends",   "DEFAULT":"end"},
    "TRAIN":     {"I":"train",  "HE":"trains",  "SHE":"trains",  "YOU":"train", "WE":"train", "THEY":"train", "IT":"trains", "DEFAULT":"train"},
    "WEAR":      {"I":"wear",   "HE":"wears",   "SHE":"wears",   "YOU":"wear",  "WE":"wear",  "THEY":"wear",  "IT":"wears",  "DEFAULT":"wear"},
    "TIE":       {"I":"tie",    "HE":"ties",    "SHE":"ties",    "YOU":"tie",   "WE":"tie",   "THEY":"tie",   "IT":"ties",   "DEFAULT":"tie"},
    "THROW":     {"I":"throw",  "HE":"throws",  "SHE":"throws",  "YOU":"throw", "WE":"throw", "THEY":"throw", "IT":"throws", "DEFAULT":"throw"},
    "CLEAN":     {"I":"clean",  "HE":"cleans",  "SHE":"cleans",  "YOU":"clean", "WE":"clean", "THEY":"clean", "IT":"cleans", "DEFAULT":"clean"},
    "FORGET":    {"I":"forget", "HE":"forgets", "SHE":"forgets", "YOU":"forget","WE":"forget","THEY":"forget","IT":"forgets","DEFAULT":"forget"},
    "GET":       {"I":"get",    "HE":"gets",    "SHE":"gets",    "YOU":"get",   "WE":"get",   "THEY":"get",   "IT":"gets",   "DEFAULT":"get"},
    "SIGN":      {"I":"sign",   "HE":"signs",   "SHE":"signs",   "YOU":"sign",  "WE":"sign",  "THEY":"sign",  "IT":"signs",  "DEFAULT":"sign"},
    "JOIN":      {"I":"join",   "HE":"joins",   "SHE":"joins",   "YOU":"join",  "WE":"join",  "THEY":"join",  "IT":"joins",  "DEFAULT":"join"},
    "IMPROVE":   {"I":"improve","HE":"improves","SHE":"improves","YOU":"improve","WE":"improve","THEY":"improve","IT":"improves","DEFAULT":"improve"},
    "MARK":      {"I":"mark",   "HE":"marks",   "SHE":"marks",   "YOU":"mark",  "WE":"mark",  "THEY":"mark",  "IT":"marks",  "DEFAULT":"mark"},
    "KEEP":      {"I":"keep",   "HE":"keeps",   "SHE":"keeps",   "YOU":"keep",  "WE":"keep",  "THEY":"keep",  "IT":"keeps",  "DEFAULT":"keep"},
    "SIT":       {"I":"sit",    "HE":"sits",    "SHE":"sits",    "YOU":"sit",   "WE":"sit",   "THEY":"sit",   "IT":"sits",   "DEFAULT":"sit"},
    "BORROW":    {"I":"borrow", "HE":"borrows", "SHE":"borrows", "YOU":"borrow","WE":"borrow","THEY":"borrow","IT":"borrows","DEFAULT":"borrow"},
    "RETURN":    {"I":"return", "HE":"returns", "SHE":"returns", "YOU":"return","WE":"return","THEY":"return","IT":"returns","DEFAULT":"return"},
    "SHARE":     {"I":"share",  "HE":"shares",  "SHE":"shares",  "YOU":"share", "WE":"share", "THEY":"share", "IT":"shares", "DEFAULT":"share"},
    "SHARPEN":   {"I":"sharpen","HE":"sharpens","SHE":"sharpens","YOU":"sharpen","WE":"sharpen","THEY":"sharpen","IT":"sharpens","DEFAULT":"sharpen"},
    "WASH":      {"I":"wash",   "HE":"washes",  "SHE":"washes",  "YOU":"wash",  "WE":"wash",  "THEY":"wash",  "IT":"washes", "DEFAULT":"wash"},
    "EXPLAIN":   {"I":"explain","HE":"explains","SHE":"explains","YOU":"explain","WE":"explain","THEY":"explain","IT":"explains","DEFAULT":"explain"},
    "LEND":      {"I":"lend",   "HE":"lends",   "SHE":"lends",   "YOU":"lend",  "WE":"lend",  "THEY":"lend",  "IT":"lends",  "DEFAULT":"lend"},
    "LOSE":      {"I":"lose",   "HE":"loses",   "SHE":"loses",   "YOU":"lose",  "WE":"lose",  "THEY":"lose",  "IT":"loses",  "DEFAULT":"lose"},
    "BREAK":     {"I":"break",  "HE":"breaks",  "SHE":"breaks",  "YOU":"break", "WE":"break", "THEY":"break", "IT":"breaks", "DEFAULT":"break"},
    "POLISH":    {"I":"polish", "HE":"polishes","SHE":"polishes","YOU":"polish","WE":"polish","THEY":"polish","IT":"polishes","DEFAULT":"polish"},
    "COMB":      {"I":"comb",   "HE":"combs",   "SHE":"combs",   "YOU":"comb",  "WE":"comb",  "THEY":"comb",  "IT":"combs",  "DEFAULT":"comb"},
    "CUT":       {"I":"cut",    "HE":"cuts",    "SHE":"cuts",    "YOU":"cut",   "WE":"cut",   "THEY":"cut",   "IT":"cuts",   "DEFAULT":"cut"},
    "STICK":     {"I":"stick",  "HE":"sticks",  "SHE":"sticks",  "YOU":"stick", "WE":"stick", "THEY":"stick", "IT":"sticks", "DEFAULT":"stick"},
    "RECITE":    {"I":"recite", "HE":"recites", "SHE":"recites", "YOU":"recite","WE":"recite","THEY":"recite","IT":"recites","DEFAULT":"recite"},
    "PREPARE":   {"I":"prepare","HE":"prepares","SHE":"prepares","YOU":"prepare","WE":"prepare","THEY":"prepare","IT":"prepares","DEFAULT":"prepare"},
    "FILL":      {"I":"fill",   "HE":"fills",   "SHE":"fills",   "YOU":"fill",  "WE":"fill",  "THEY":"fill",  "IT":"fills",  "DEFAULT":"fill"},
    "RING":      {"I":"ring",   "HE":"rings",   "SHE":"rings",   "YOU":"ring",  "WE":"ring",  "THEY":"ring",  "IT":"rings",  "DEFAULT":"ring"},
    "HIT":       {"I":"hit",    "HE":"hits",    "SHE":"hits",    "YOU":"hit",   "WE":"hit",   "THEY":"hit",   "IT":"hits",   "DEFAULT":"hit"},
    "PUSH":      {"I":"push",   "HE":"pushes",  "SHE":"pushes",  "YOU":"push",  "WE":"push",  "THEY":"push",  "IT":"pushes", "DEFAULT":"push"},
    "TEAR":      {"I":"tear",   "HE":"tears",   "SHE":"tears",   "YOU":"tear",  "WE":"tear",  "THEY":"tear",  "IT":"tears",  "DEFAULT":"tear"},
    "DISTURB":   {"I":"disturb","HE":"disturbs","SHE":"disturbs","YOU":"disturb","WE":"disturb","THEY":"disturb","IT":"disturbs","DEFAULT":"disturb"},
    "TEASE":     {"I":"tease",  "HE":"teases",  "SHE":"teases",  "YOU":"tease", "WE":"tease", "THEY":"tease", "IT":"teases", "DEFAULT":"tease"},
    "STEAL":     {"I":"steal",  "HE":"steals",  "SHE":"steals",  "YOU":"steal", "WE":"steal", "THEY":"steal", "IT":"steals", "DEFAULT":"steal"},
    "SPILL":     {"I":"spill",  "HE":"spills",  "SHE":"spills",  "YOU":"spill", "WE":"spill", "THEY":"spill", "IT":"spills", "DEFAULT":"spill"},
    "COPY":      {"I":"copy",   "HE":"copies",  "SHE":"copies",  "YOU":"copy",  "WE":"copy",  "THEY":"copy",  "IT":"copies", "DEFAULT":"copy"},
    "HIDE":      {"I":"hide",   "HE":"hides",   "SHE":"hides",   "YOU":"hide",  "WE":"hide",  "THEY":"hide",  "IT":"hides",  "DEFAULT":"hide"},
    "HEAR":      {"I":"hear",   "HE":"hears",   "SHE":"hears",   "YOU":"hear",  "WE":"hear",  "THEY":"hear",  "IT":"hears",  "DEFAULT":"hear"},
    "FALL":      {"I":"fall",   "HE":"falls",   "SHE":"falls",   "YOU":"fall",  "WE":"fall",  "THEY":"fall",  "IT":"falls",  "DEFAULT":"fall"},
    "HURT":      {"I":"hurt",   "HE":"hurts",   "SHE":"hurts",   "YOU":"hurt",  "WE":"hurt",  "THEY":"hurt",  "IT":"hurts",  "DEFAULT":"hurt"},
    "PAIN":      {"I":"pain",   "HE":"pains",   "SHE":"pains",   "YOU":"pain",  "WE":"pain",  "THEY":"pain",  "IT":"pains",  "DEFAULT":"pain"},
    "FEEL":      {"I":"feel",   "HE":"feels",   "SHE":"feels",   "YOU":"feel",  "WE":"feel",  "THEY":"feel",  "IT":"feels",  "DEFAULT":"feel"},
    "BEAT":      {"I":"beat",   "HE":"beats",   "SHE":"beats",   "YOU":"beat",  "WE":"beat",  "THEY":"beat",  "IT":"beats",  "DEFAULT":"beat"},
    "FIGHT":     {"I":"fight",  "HE":"fights",  "SHE":"fights",  "YOU":"fight", "WE":"fight", "THEY":"fight", "IT":"fights", "DEFAULT":"fight"},
    "CRY":       {"I":"cry",    "HE":"cries",   "SHE":"cries",   "YOU":"cry",   "WE":"cry",   "THEY":"cry",   "IT":"cries",  "DEFAULT":"cry"},
    "SHOUT":     {"I":"shout",  "HE":"shouts",  "SHE":"shouts",  "YOU":"shout", "WE":"shout", "THEY":"shout", "IT":"shouts", "DEFAULT":"shout"},
    "BULLY":     {"I":"bully",  "HE":"bullies", "SHE":"bullies", "YOU":"bully", "WE":"bully", "THEY":"bully", "IT":"bullies","DEFAULT":"bully"},
    "SLAP":      {"I":"slap",   "HE":"slaps",   "SHE":"slaps",   "YOU":"slap",  "WE":"slap",  "THEY":"slap",  "IT":"slaps",  "DEFAULT":"slap"},
    "KICK":      {"I":"kick",   "HE":"kicks",   "SHE":"kicks",   "YOU":"kick",  "WE":"kick",  "THEY":"kick",  "IT":"kicks",  "DEFAULT":"kick"},
    "CHEAT":     {"I":"cheat",  "HE":"cheats",  "SHE":"cheats",  "YOU":"cheat", "WE":"cheat", "THEY":"cheat", "IT":"cheats", "DEFAULT":"cheat"},
    "COMPLAIN":  {"I":"complain","HE":"complains","SHE":"complains","YOU":"complain","WE":"complain","THEY":"complain","IT":"complains","DEFAULT":"complain"},
    "SCOLD":     {"I":"scold",  "HE":"scolds",  "SHE":"scolds",  "YOU":"scold", "WE":"scold", "THEY":"scold", "IT":"scolds", "DEFAULT":"scold"},
    "STOP":      {"I":"stop",   "HE":"stops",   "SHE":"stops",   "YOU":"stop",  "WE":"stop",  "THEY":"stop",  "IT":"stops",  "DEFAULT":"stop"},
    "LOOK":      {"I":"look",   "HE":"looks",   "SHE":"looks",   "YOU":"look",  "WE":"look",  "THEY":"look",  "IT":"looks",  "DEFAULT":"look"},
}

# Past tense: verb base → past form
PAST_TENSE = {
    "GO":"went",   "EAT":"ate",     "READ":"read",    "DRINK":"drank",
    "PLAY":"played","RUN":"ran",    "SING":"sang",    "DANCE":"danced",
    "HELP":"helped","LEARN":"learned","TEACH":"taught","SLEEP":"slept",
    "WORK":"worked","COME":"came",  "WALK":"walked",  "STUDY":"studied",
    "LOVE":"loved", "LIKE":"liked", "KNOW":"knew",    "UNDERSTAND":"understood",
    "LISTEN":"listened","WRITE":"wrote","DRAW":"drew", "COUNT":"counted",
    "PASS":"passed","WIN":"won",    "ASK":"asked",    "USE":"used",
    "CARRY":"carried","MAKE":"made","COOK":"cooked",  "WATCH":"watched",
    "HAVE":"had",  "MEET":"met",    "SEE":"saw",      "GIVE":"gave",
    "DO":"did",    "TAKE":"took",   "BRING":"brought","BUY":"bought",
    "OPEN":"opened","CLOSE":"closed","SPEAK":"spoke", "TALK":"talked",
    "THINK":"thought","WANT":"wanted","NEED":"needed","WAIT":"waited",
    "SHOW":"showed","CALL":"called","LIVE":"lived",   "STAY":"stayed",
    "DREAM":"dreamed","RAIN":"rained",
    "REPEAT":"repeated","CALCULATE":"calculated","COMPLETE":"completed","CHECK":"checked",
    "RAISE":"raised","RECYCLE":"recycled","SUBMIT":"submitted","SOLVE":"solved",
    "FOLLOW":"followed","PRACTICE":"practiced","START":"started","END":"ended",
    "TRAIN":"trained","WEAR":"wore","TIE":"tied","THROW":"threw",
    "CLEAN":"cleaned","FORGET":"forgot","GET":"got","SIGN":"signed",
    "JOIN":"joined","IMPROVE":"improved","MARK":"marked","KEEP":"kept","SIT":"sat",
    "BORROW":"borrowed","RETURN":"returned","SHARE":"shared","SHARPEN":"sharpened",
    "WASH":"washed","EXPLAIN":"explained","LEND":"lent","LOSE":"lost","BREAK":"broke",
    "POLISH":"polished","COMB":"combed","CUT":"cut","STICK":"stuck","RECITE":"recited",
    "PREPARE":"prepared","FILL":"filled","RING":"rang",
    "HIT":"hit","PUSH":"pushed","TEAR":"tore","DISTURB":"disturbed",
    "TEASE":"teased","STEAL":"stole","SPILL":"spilled","COPY":"copied",
    "HIDE":"hid","HEAR":"heard","FALL":"fell","HURT":"hurt",
    "PAIN":"pained","FEEL":"felt",
    "BEAT":"beat","FIGHT":"fought","CRY":"cried","SHOUT":"shouted",
    "BULLY":"bullied","SLAP":"slapped","KICK":"kicked","CHEAT":"cheated",
    "COMPLAIN":"complained","SCOLD":"scolded","STOP":"stopped","LOOK":"looked",
}

# REVERSE past-tense map: inflected form → base verb
# e.g. "WENT" → "GO", "ATE" → "EAT"
PAST_TO_BASE = {v.upper(): k for k, v in PAST_TENSE.items()}
# add irregular edge cases
PAST_TO_BASE.update({
    "GONE":"GO", "EATEN":"EAT", "DRUNK":"DRINK",
    "SUNG":"SING", "RAN":"RUN",
})

# Auxiliary / helper words to strip during normalization
# These carry no content in ISL-to-English glossing
STRIP_AUXILIARIES = {
    "AM","IS","ARE","WAS","WERE",
    "DO","DOES","DID",
    "WILL","WOULD","CAN","COULD","SHALL","SHOULD","MAY","MIGHT",
    "HAVE","HAS","HAD",    # only when used as aux, not "HAVE" gloss verb
}

# Location nouns → need "to" before them with motion verbs
LOCATION_NOUNS = {"SCHOOL","HOME","MARKET","PARK","CINEMA","HOSPITAL",
                  "CHURCH","TEMPLE","MOSQUE","OFFICE","GARDEN","FIELD",
                  "LIBRARY","ROOM","CLASS","GROUND","CLASSROOM","PLAYGROUND","CORRIDOR",
                  "CANTEEN","WASHROOM"}

# Countable nouns → need "a / an"
COUNTABLE_NOUNS = {
    "BOOK","BALL","PEN","PENCIL","BAG","FRIEND","TEACHER","DOCTOR",
    "STUDENT","BROTHER","SISTER","BOY","GIRL","QUESTION","ANSWER",
    "DREAM","TRIP","DRAWING","GAME","STORY","LETTER","FLOWER","TREE",
    "CHAIR","TABLE","CAR","BUS","TRAIN","HOUSE","SHOP","EXAM",
    "CLASSROOM","MARKER","TIMETABLE","ASSIGNMENT","TEST","QUIZ","MARK","GRADE",
    "LUNCHBOX","TEXTBOOK","WORKBOOK","ATLAS","GLOBE","WORKSHEET","HANDOUT",
    "PARAGRAPH","SUMMARY","EXAMPLE","REMINDER","NOTICE","ANNOUNCEMENT","PERIOD",
    "EVENT","COMPETITION","PRIZE","REWARD","PARTNER","PREFECT","CLASSMATE",
    "SCHOOLMATE","VISITOR","GUARDIAN","COUNSELLOR","DUSTBIN","MATCH","COACH",
    "CLOUD","APPLICATION","SHOELACE","ERASER","SHARPENER","RULER","SCALE",
    "CRAYON","NOTEBOOK","DIARY","FOLDER","COMPASS","PAINTBRUSH","STAPLER",
    "UNIFORM","BELT","BADGE","SWEATER","RAINCOAT","UMBRELLA","WATCH",
    "HANDKERCHIEF","STORYBOOK","POEM","ESSAY","DESK","BENCH",
}

# WH-words
WH_WORDS = {"WHERE","WHAT","WHO","WHEN","WHY","HOW"}

# Temporal markers
PAST_MARKERS    = {"YESTERDAY","BEFORE","LAST"}
FUTURE_MARKERS  = {"TOMORROW","LATER","NEXT"}
PRESENT_MARKERS = {"TODAY","NOW"}

# Subjects
SUBJECT_MAP = {
    "I":"I","HE":"he","SHE":"she","YOU":"you",
    "WE":"we","THEY":"they","IT":"it",
}

# Adjectives / stative predicates (use BE)
ADJECTIVES = {
    "HAPPY","SAD","ANGRY","TIRED","HUNGRY","THIRSTY","SICK","WELL",
    "TALL","SHORT","BIG","SMALL","FAST","SLOW","GOOD","BAD",
    "HOT","COLD","WARM","CLEAN","DIRTY","BUSY","FREE","READY",
    "AFRAID","BORED","EXCITED","SURPRISED","PROUD","SORRY","FINE",
    "NEAT","MESSY","BRIGHT","IMPORTANT","NICE","OPEN","HEAVY","SHARP","FULL","LATE","PRESENT","ABSENT",
    "BROKEN","DARK","NOISY","CROWDED","DIFFICULT","HARD","MISSING","CONFUSING","WRONG","DIZZY",
}

# Identity nouns (use "a/an" with BE)
IDENTITY_NOUNS = {
    "DOCTOR","TEACHER","STUDENT","BOY","GIRL","MAN","WOMAN",
    "CHILD","FRIEND","BROTHER","SISTER","FATHER","MOTHER",
    "NURSE","ENGINEER","FARMER","DRIVER","HEADMASTER","HEADMISTRESS",
    "PREFECT","CLASSMATE","SCHOOLMATE","PARTNER","COACH","COUNSELLOR",
}

# BE conjugations
BE_PRESENT = {"I":"am","HE":"is","SHE":"is","YOU":"are","WE":"are","THEY":"are","IT":"is","DEFAULT":"is"}
BE_PAST    = {"I":"was","HE":"was","SHE":"was","YOU":"were","WE":"were","THEY":"were","IT":"was","DEFAULT":"was"}

# DO auxiliary for negation / questions
DO_AUX = {"I":"do","HE":"does","SHE":"does","YOU":"do","WE":"do","THEY":"do","IT":"does","DEFAULT":"do"}

# Motion verbs that take "to LOCATION"
MOTION_VERBS = {"GO","COME","WALK","RUN","TRAVEL","MOVE","FLY","RIDE"}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def add_article(word: str) -> str:
    w = word.lower()
    return ("an " if w[0] in "aeiou" else "a ") + w


def render_object(token: str, verb: str = "") -> str:
    """Return the English form of a gloss object token."""
    up = token.upper()
    if up in LOCATION_NOUNS and verb.upper() in MOTION_VERBS:
        return "to " + token.lower()
    if up in COUNTABLE_NOUNS:
        return add_article(token)
    return token.lower()


def render_predicate(token: str) -> str:
    """Return the English form of a stative predicate token."""
    up = token.upper()
    if up in IDENTITY_NOUNS:
        return add_article(token)
    if up in ADJECTIVES:
        return token.lower()
    return token.lower()


def get_be(subject: str, tense: str) -> str:
    s = subject.upper()
    return (BE_PAST if tense == "past" else BE_PRESENT).get(s, "is")


def get_do(subject: str) -> str:
    return DO_AUX.get(subject.upper(), "do")


def conjugate(verb: str, subject: str, tense: str) -> str:
    """Return the correct verb form."""
    up = verb.upper()
    s  = subject.upper()
    if tense == "past":
        return PAST_TENSE.get(up, verb.lower() + "ed")
    if tense == "future":
        return VERB_CONJUGATIONS.get(up, {}).get("DEFAULT", verb.lower())
    return VERB_CONJUGATIONS.get(up, {}).get(s, VERB_CONJUGATIONS.get(up, {}).get("DEFAULT", verb.lower()))


# ---------------------------------------------------------------------------
# Main Translator
# ---------------------------------------------------------------------------

class RuleBasedTranslator:
    """Translates ISL gloss sequences to natural English."""

    def translate(self, gloss_input: str) -> dict:
        raw_tokens = gloss_input.strip().upper().split()
        tokens = self._normalize(raw_tokens)
        return self._translate(tokens, original=" ".join(raw_tokens))

    # ------------------------------------------------------------------
    # Step 0: Input normalization
    #   - Replace NOT → NEG
    #   - Map past-tense forms back to base verb  (ATE→EAT, WENT→GO)
    #   - Strip auxiliary verbs (DID, AM, IS, ARE…) that add no gloss info
    #   - Keep tense markers / subjects / known glosses intact
    # ------------------------------------------------------------------
    def _normalize(self, tokens: list) -> list:
        out = []
        skip_next = False
        for i, t in enumerate(tokens):
            if skip_next:
                skip_next = False
                continue

            # "DID NOT" or "DO NOT" or "DOES NOT" → NEG  (and mark past if DID)
            if t in {"DID","DO","DOES","DIDN'T","DON'T","DOESN'T"} and \
               i + 1 < len(tokens) and tokens[i+1] in {"NOT","NEG"}:
                if t == "DID":
                    out.append("YESTERDAY_AUX")   # internal past marker
                out.append("NEG")
                skip_next = True
                continue

            # Bare DID used alone → past tense marker
            if t == "DID":
                out.append("YESTERDAY_AUX")
                continue

            # NOT (bare) → NEG
            if t in {"NOT","NO","NEG","N'T","DONT","DOESN'T","DIDN'T"}:
                out.append("NEG")
                continue

            # Strip plain auxiliaries (IS, AM, ARE, DO, DOES, WILL…)
            # but KEEP "HAVE" or "DO" when used as a content verb (e.g. I HAVE BOOK, I DO THAT)
            if t in STRIP_AUXILIARIES:
                next_tok = tokens[i+1].upper() if i + 1 < len(tokens) else ""
                if t == "HAVE" and (not next_tok or next_tok not in (STRIP_AUXILIARIES | {"NOT", "NEG"})):
                    out.append(t)
                elif t in {"DO", "DOES"} and next_tok in {"THAT", "THIS", "IT", "HOMEWORK", "WORK", "SOMETHING", "NOTHING"}:
                    out.append("DO")
                elif t == "DID" and next_tok in {"THAT", "THIS", "IT", "HOMEWORK", "WORK", "SOMETHING", "NOTHING"}:
                    out.append("YESTERDAY_AUX")
                    out.append("DO")
                # else drop it silently
                continue

            # Map inflected past forms → base verb
            if t in PAST_TO_BASE:
                out.append(PAST_TO_BASE[t])
                continue

            out.append(t)

        return out

    # ------------------------------------------------------------------
    # Step 1-N: Core translation pipeline
    # ------------------------------------------------------------------
    def _translate(self, tokens: list, original: str = "") -> dict:

        # ── 0. Extract leading vocative (MAAM / SIR / PLEASE) ─────────
        vocative = None
        if tokens and tokens[0] in {"MAAM", "MA'AM", "MADAM", "SIR", "PLEASE"}:
            v = tokens[0]
            vocative = "Ma'am" if v in {"MAAM", "MA'AM", "MADAM"} else v.capitalize()
            tokens = tokens[1:]

        # ── 1. Extract tense ──────────────────────────────────────────
        tense = "present"
        tense_word = None
        clean = []
        for t in tokens:
            if t in PAST_MARKERS or t == "YESTERDAY_AUX":
                tense = "past"
                if t != "YESTERDAY_AUX":
                    tense_word = t.lower()
            elif t in FUTURE_MARKERS:
                tense = "future"
                tense_word = t.lower()
            elif t in PRESENT_MARKERS:
                tense = "present"
                tense_word = t.lower()
            else:
                clean.append(t)
        tokens = clean

        # ── 2. Extract NEG ────────────────────────────────────────────
        negative = "NEG" in tokens
        tokens   = [t for t in tokens if t != "NEG"]

        # ── 3. Extract WH-word ────────────────────────────────────────
        wh_word = None
        for t in tokens:
            if t in WH_WORDS:
                wh_word = t
                break
        tokens = [t for t in tokens if t not in WH_WORDS]

        # ── 4. Identify subject ───────────────────────────────────────
        subject = "DEFAULT"
        remaining = []
        for t in tokens:
            if subject == "DEFAULT" and t in SUBJECT_MAP:
                subject = t
            else:
                remaining.append(t)
        tokens = remaining

        # ── 5. Identify verb (last recognizable verb in remaining) ────
        verb = None
        objects = []
        for t in reversed(tokens):
            if t.upper() in VERB_CONJUGATIONS:
                verb = t
                idx  = tokens.index(t)
                objects = tokens[:idx] + tokens[idx+1:]
                break
        if verb is None:
            objects = tokens   # no verb found; treat all as predicate/object

        subject_eng = SUBJECT_MAP.get(subject, subject.lower()) if subject != "DEFAULT" else ""

        # ── 6. Build English sentence ─────────────────────────────────
        sent_type = "question" if wh_word else ("negative" if negative else "statement")

        if wh_word:
            sentence = self._build_question(wh_word, subject_eng, verb, objects, tense, subject)
        elif verb:
            sentence = self._build_statement(subject_eng, verb, objects, tense, negative, subject)
        else:
            # Stative: only use BE if predicates look like adjectives/nouns
            if objects and all(o.upper() in ADJECTIVES | IDENTITY_NOUNS for o in objects):
                sentence = self._build_stative(subject_eng, objects, tense, negative, subject)
            elif objects:
                # Unknown verb-like words as predicate — do our best
                pred = " ".join(o.lower() for o in objects)
                be   = get_be(subject, tense)
                if negative:
                    be += " not"
                sentence = f"{subject_eng} {be} {pred}" if subject_eng else pred
            else:
                sentence = subject_eng or "..."

        # ── 7. Append time word ───────────────────────────────────────
        end_punc = "?" if wh_word else "."
        sentence  = sentence.rstrip(".?! ")
        if tense_word:
            sentence += f" {tense_word}"
        sentence += end_punc

        # ── 8. Capitalize & re-attach vocative if any ─────────────────
        sentence = sentence[0].upper() + sentence[1:] if sentence else sentence
        if vocative:
            sentence = f"{vocative}, {sentence[0].lower()}{sentence[1:]}" if sentence else vocative

        return {
            "translation":   sentence,
            "tense":         tense,
            "sentence_type": sent_type,
            "model":         "rule-based",
            "glosses":       original.split() if original else [],
        }

    # ------------------------------------------------------------------
    # Sentence builders
    # ------------------------------------------------------------------

    def _build_statement(self, subject_eng, verb, objects, tense, negative, subject_key):
        obj_parts = " ".join(render_object(o, verb) for o in objects)
        obj_str   = (" " + obj_parts) if obj_parts else ""

        if tense == "future":
            aux      = "will not" if negative else "will"
            vb       = VERB_CONJUGATIONS.get(verb.upper(), {}).get("DEFAULT", verb.lower())
            return f"{subject_eng} {aux} {vb}{obj_str}"

        if negative:
            if tense == "past":
                return f"{subject_eng} did not {VERB_CONJUGATIONS.get(verb.upper(), {}).get('DEFAULT', verb.lower())}{obj_str}"
            do = get_do(subject_key)
            vb = VERB_CONJUGATIONS.get(verb.upper(), {}).get("DEFAULT", verb.lower())
            return f"{subject_eng} {do} not {vb}{obj_str}"

        vb = conjugate(verb, subject_key, tense)
        return f"{subject_eng} {vb}{obj_str}"

    def _build_stative(self, subject_eng, predicates, tense, negative, subject_key):
        be   = get_be(subject_key, tense)
        be   = be + " not" if negative else be
        pred = " ".join(render_predicate(p) for p in predicates)
        return f"{subject_eng} {be} {pred}"

    def _build_question(self, wh_word, subject_eng, verb, objects, tense, subject_key):
        wh = wh_word.lower()

        # "NAME WHAT" / "AGE WHAT" → "What is your name?"
        if wh_word == "WHAT":
            if objects:
                field = objects[0].lower()
                if subject_eng:
                    poss_map = {"i":"my","he":"his","she":"her","you":"your","we":"our","they":"their","it":"its"}
                    poss = poss_map.get(subject_eng.lower(), subject_eng.lower()+"'s")
                    return f"what is {poss} {field}"
                return f"what is {field}"
            vb = conjugate(verb, subject_key, tense) if verb else "is"
            return f"what {subject_eng} {vb}"

        # "LIVE WHERE" / "GO WHERE" → "Where do you live?"
        if wh_word == "WHERE":
            do_aux = get_do(subject_key)
            vb     = VERB_CONJUGATIONS.get(verb.upper() if verb else "", {}).get(
                         "DEFAULT", verb.lower() if verb else "live")
            if subject_eng:
                return f"where {do_aux} {subject_eng} {vb}"
            return f"where {vb}"

        if wh_word == "WHO":
            vb = conjugate(verb, subject_key, tense) if verb else "is it"
            return f"who {vb}"

        if wh_word == "WHEN":
            do_aux = get_do(subject_key)
            vb     = VERB_CONJUGATIONS.get(verb.upper() if verb else "", {}).get("DEFAULT", verb.lower() if verb else "")
            return f"when {do_aux} {subject_eng} {vb}"

        if wh_word == "HOW":
            if objects:
                return f"how {subject_eng} {objects[0].lower()}"
            return f"how is {subject_eng}"

        # generic fallback
        return f"{wh} {subject_eng} {verb.lower() if verb else ''}"


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t = RuleBasedTranslator()

    tests = [
        # Core ISL glosses
        "I SCHOOL GO",
        "YESTERDAY I SCHOOL GO",
        "TOMORROW I SCHOOL GO",
        "HE FOOD EAT",
        "SHE BOOK READ",
        "YOU LIVE WHERE",
        "HE SCHOOL GO NEG",
        "SHE HAPPY",
        # Mixed / English-influenced input
        "I DID NOT EAT",
        "I DID NOT ATE",
        "I NOT EAT",
        "HE DOES NOT GO SCHOOL",
        "SHE IS HAPPY",
        "I AM TIRED",
        "YESTERDAY I WENT SCHOOL",
        "TOMORROW HE WILL PLAY",
        "I HAVE BOOK",
        "YOU NAME WHAT",
        "THEY WIN GAME",
        "WE DID NOT COME",
    ]

    print("=" * 65)
    print("  ISL Gloss-to-English Translator  v2")
    print("=" * 65)
    for g in tests:
        r = t.translate(g)
        print(f"  Gloss  : {g}")
        print(f"  English: {r['translation']}")
        print(f"  [{r['tense']} | {r['sentence_type']}]")
        print("-" * 65)
