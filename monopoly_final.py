from __future__ import annotations

import csv
import os
import json
import hashlib
import time
from contextlib import contextmanager
import math
from collections import Counter
from functools import lru_cache
import random
import sys
import queue
import threading
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# =====================================================================
# 1. CENTRAL PROJECT SETTINGS
# =====================================================================
RUN_MODE = "train-test"  # safe IDE default; CRC selects benchmark, research, aggregate explicitly
# Phase 4 settings. train-test is the safe initial IDE mode; full includes training if enabled.
RUN_DQN_TRAINING = True
DQN_DEVICE = "auto"  # auto, cpu, cuda, cuda:0, mps
DQN_CPU_THREADS = 2
DQN_REWARD_MODE = "potential"  # terminal or potential
DQN_SHAPING_SCALE = 0.1
DQN_HIDDEN = ((256,128),(128,64),(128,))
DQN_LR = 0.0003
DQN_BATCH_SIZE = 128
DQN_REPLAY_CAPACITY = 50_000
DQN_EPS_START = 1.0
DQN_EPS_END = 0.05
DQN_DECAY_FRACTION = 0.8
DQN_TARGET_INTERVAL = 1000
DQN_WARMUP = 2000
DQN_N_STEP = 10
DQN_GRAD_CLIP = 10.0
DQN_UPDATE_EVERY = 4  # optimizer update every four learner decisions after warmup
DQN_TRAIN_GAMES = 100_000  # per independent model; resume requires same planned schedule
DQN_VALIDATION_GAMES = 200
DQN_VALIDATION_EVERY = 500
DQN_EVAL_GAMES = 2_000  # per lineup; research automatically evaluates
DQN_EVAL_LINEUPS = (("Reserve Bot",)*3,) + tuple((name,"Reserve Bot","Reserve Bot") for name in ("All-In","Railroad Tycoon","Diehard","Coin Flip"))
DQN_EVALUATION_MODEL = "dqn_best.pt"
DQN_CHECKPOINT_EVERY = 100
DQN_PROGRESS_EVERY = 100
DQN_EVAL_PROGRESS = 100
DQN_RESUME = False
DQN_STOP_AFTER = None  # optional episode boundary pause; retain original DQN_TRAIN_GAMES
DQN_SAVE_REPLAY = False  # optional, large disk cost; default resume refills buffer
DQN_OUTPUT_DIR = "neural"
DQN_TEST_DIR = "neural_test"
DQN_TEST_GAMES = 20
DQN_TEST_MAX_ROUNDS = 150
DQN_TEST_EVAL_GAMES = 8
DQN_TRAIN_SEED_BLOCK = 9  # legacy reserved block; production uses training_seed()
DQN_VALIDATION_SEED_BLOCK = 10
DQN_EVAL_SEED_BLOCK = 20  # subsequent lineups use consecutive blocks
DQN_TEST_SEED_BLOCK = 11
DQN_TEST_VAL_BLOCK = 12
DQN_TEST_EVAL_BLOCK = 13
# Phase 3: one learning seat, fixed opponents, undiscounted finite-horizon win objective.
MDP_OPPONENTS = ("Reserve Bot", "Reserve Bot", "Reserve Bot")
MDP_GAMMA = 1.0
MDP_TEST_GAMES = 12
MDP_TEST_MAX_ROUNDS = 150
MDP_SEED_BLOCK = 8
MDP_MAX_ACTIONS = 96  # padded candidate slots, not globally fixed action meanings
MDP_MANAGEMENT_LIMIT = 8  # bounded asset-management decisions per turn
MDP_TRADE_CANDIDATES = 64
MDP_AUCTION_FRACTIONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
RUN_MDP_SMOKE_TEST = True  # small random-policy integration test in full/quick mode
RUN_FULL_SIMULATION = True
RUN_MARKOV_CHAIN = True
RUN_DIEHARD_SWEEP = True
RUN_STRATEGY_EXPERIMENTS = True
RUN_MODEL_VALIDATION = True
SAVE_GRAPHS = True
AUTO_SELECT_DIEHARD_COLOR = True  # True: select the best sweep color before baseline games
GAMES_PER_COLOR = 2000
GAMES_PER_EXPERIMENT = 10_000
RATIONAL = "Reserve Bot"
FOCAL = ["All-In", "Railroad Tycoon", "Diehard", "Coin Flip"]
COLORS = ["Brown", "Light Blue", "Pink", "Orange", "Red", "Yellow", "Green", "Dark Blue"]
TV_TOLERANCE = 0.01
N_OPPONENTS = 3  # theoretical four-player investment analysis
FIGURES_DIR = "figures"

NUM_PLAYERS = 4                 # Number of players (2 to 8); must match len(STRATEGY_LINEUP)
NUM_REPLICATES = 10000          # Number of games to simulate (10,000 gives about +/-1% on win rates)
RANDOM_SEED = 42                # common benchmark/validation/evaluation base; do not vary per model
MODEL_SEED = int(os.environ.get("MONOPOLY_SEED", "42"))
MODEL_SEEDS = (42,43,44,45,46)
TRAIN_SEED_BASE = 1_000_000_000
# The submission script sets the root; local runs use separate named folders.
ROOT_OVERRIDE = os.environ.get("MODEL_OUTPUT_DIR")
LOCAL_ROOT = Path(__file__).resolve().parent
BENCHMARK_ROOT = os.environ.get("MONOPOLY_BENCHMARK_DIR")
AGGREGATE_ROOTS = os.environ.get("MONOPOLY_MODEL_DIRS")  # os.pathsep-separated paths
RUN_ROOT = None
# Final study modes preserve Phase 4 engine and neural architecture.
FINAL_MODES = ("benchmark", "research", "aggregate")
RESEARCH_DIRECT_MATCHUPS = True
RESEARCH_COMMON_MATCHUP = True
RESERVE_BASELINE_SEED_BLOCK = 14

SEED_BLOCK = 10_000_000         # disjoint blocks for each experiment and validation
# Sweep colors deliberately share the same starting seeds (paired design).
# Sweep vs. baseline vs. focal experiments vs. movement use disjoint blocks.
DIEHARD_SEED_BLOCK = 1
MOVEMENT_SEED_BLOCK = 6
FOCAL_SEED_BLOCK = 2
EXPERIMENT1_SEED_BLOCK = 7  # used only if baseline cannot be reused
MAX_ROUNDS = 2000               # Unresolved games stop here (and do NOT count as wins)

# Output settings
PRINT_EVENTS = False            # Print individual actions (only for LOG_REPLICATE)
SAVE_LOG = False                # True: create a detailed log for ONE selected game
LOG_REPLICATE = 1               # Which replicate to log if SAVE_LOG is True (1-based)
LOG_FILE = "monopoly_game_log.txt"
SHOW_PROGRESS_EVERY = 1000      # Print progress every N games; 0 disables progress
SAVE_RESULTS_CSV = True         # Save individual outcomes + aggregated statistics to CSV
OUTPUT_DIR = "results"          # All CSV output goes in this folder (created if missing)
REPLICATES_FILE = "monopoly_replicate_results.csv"
SUMMARY_FILE = "monopoly_summary_results.csv"
STRATEGY_FILE = "strategy_results.csv"
LANDING_FILE = "landing_counts_full_games.csv"
MOVEMENT_FILE = "landing_counts_movement_only.csv"
RENT_FILE = "rent_check.csv"

# Strategy experiment settings
STRATEGY_LINEUP = ["All-In", "Railroad Tycoon", "Diehard", "Coin Flip"]
DIEHARD_COLORS = ("Orange",)    # fallback when AUTO_SELECT_DIEHARD_COLOR is False
ROTATE_TURN_ORDER = True        # Rotate seats each game so every strategy goes first equally often
# Auctions and trades respect each strategy: only players whose strategy wants a property
# bid on it or buy it in a trade. Trading is needed for games to end: with it off, color
# sets end up split between players and most games never finish (72 of 100 in a test).
AUCTIONS_ON = True              # Official rule: a declined property goes to auction
TRADING_ON = True               # Bot trading window every five rounds

# Movement-only check (Check 1 against the Markov chain)
RUN_MOVEMENT_CHECK = True
MOVEMENT_ROLLS = 1_000_000      # total recorded movement steps across all batches
MOVEMENT_BATCHES = 10          # equal-length independent runs, 100,000 steps each
MOVEMENT_BATCH_FILE = "movement_batch_frequencies.csv"
RUN_LITERATURE_COMPARISON = True
IN_JAIL_INDEX = 40              # Landing-counter slot for "In Jail" (square 10 = Just Visiting)

# Game rules and AI behavior (same as previous version)
STARTING_CASH = 1500
GO_SALARY = 200
JAIL_FINE = 50
TRADE_EVERY_N_ROUNDS = 5        # AI timing restriction, not an official rule
DATA_FILE = Path(__file__).resolve().parent / "monopoly.csv"
PURCHASE_RESERVE = 120
DEVELOPMENT_RESERVE = 150
JAIL_EARLY_UNOWNED_FRACTION = 0.25  # leave early while >= 25% of deeds unowned
AUCTION_OPENING_BID = 10
TRADE_CASH_INCREMENT = 25
TRADE_GROUP_BONUS = 0.75  # heuristic valuation premium per deed in complete set
TRADE_NEAR_GROUP_BONUS = 0.20
TRADE_MAX_CASH = 1000
CHECK_INVARIANTS = False  # costly; enabled in rule tests
# Rules reference: Hasbro Classic US C1009/G0009; older classic rulebook
# clarifies full-group hotel liquidation when houses are unavailable.
# Dataset: https://calmcode.io/datasets/monopoly (user-supplied local CSV).
# The CSV only covers streets; remaining board spaces are rule specifications.
MAX_BUILDS_PER_TURN = 5         # AI choice, not a game-rule limit

# BOARD 

@dataclass
class Space:
    name: str
    kind: str = "other"           # street, railroad, utility, tax, chance, chest, etc.
    group: str = ""
    price: int = 0
    rents: tuple[int, ...] = ()   # street: 0 to 4 houses, then hotel
    build_cost: int = 0
    tax: int = 0
    owner: Optional[int] = None  # player ID, or None
    buildings: int = 0           # 0,1,2,3,4 houses; 5 means a hotel
    mortgaged: bool = False


# Expected street positions and names from Classic US board. The CSV supplies
# all prices, rents, development costs and groups, not merely a cross-check.
STREET_NAMES = {
    1: "Mediterranean Avenue", 3: "Baltic Avenue", 6: "Oriental Avenue",
    8: "Vermont Avenue", 9: "Connecticut Avenue", 11: "St. Charles Place",
    13: "States Avenue", 14: "Virginia Avenue", 16: "St. James Place",
    18: "Tennessee Avenue", 19: "New York Avenue", 21: "Kentucky Avenue",
    23: "Indiana Avenue", 24: "Illinois Avenue", 26: "Atlantic Avenue",
    27: "Ventnor Avenue", 29: "Marvin Gardens", 31: "Pacific Avenue",
    32: "North Carolina Avenue", 34: "Pennsylvania Avenue", 37: "Park Place",
    39: "Boardwalk",
}
COLOR_ALIASES = {"purple": "Brown", "brown": "Brown", "light_blue": "Light Blue",
                 "pink": "Pink", "orange": "Orange", "red": "Red",
                 "yellow": "Yellow", "green": "Green", "blue": "Dark Blue",
                 "dark_blue": "Dark Blue"}
EXPECTED_GROUPS = dict(zip(STREET_NAMES, ["Brown"]*2 + ["Light Blue"]*3 +
    ["Pink"]*3 + ["Orange"]*3 + ["Red"]*3 + ["Yellow"]*3 + ["Green"]*3 + ["Dark Blue"]*2))
RENT_COLUMNS = ("rent", "house_1", "house_2", "house_3", "house_4", "hotel")

@lru_cache(maxsize=1)
def load_street_data():
    """Read and validate the actual CSV once; never silently replace missing data."""
    required = {"name", "tile", "color", "deed_cost", "house_cost", *RENT_COLUMNS}
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Place the original Calmcode monopoly.csv beside this script: {DATA_FILE}")
    streets = {}
    with DATA_FILE.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Missing dataset columns: {required - set(reader.fieldnames or [])}")
        for row in reader:
            name = row["name"].strip()
            tile = int(row["tile"])
            # Verified error in the supplied file: these two names are swapped.
            if (name, tile) == ("Tennessee Avenue", 16):
                tile = 18
            elif (name, tile) == ("St. James Place", 18):
                tile = 16
            if tile in streets or STREET_NAMES.get(tile) != name:
                raise ValueError(f"Unexpected/duplicate street: {name}, tile {tile}")
            group = COLOR_ALIASES[row["color"].strip().lower()]
            if group != EXPECTED_GROUPS[tile]:
                raise ValueError(f"Wrong color group for {name}: {group}")
            price, cost = int(row["deed_cost"]), int(row["house_cost"])
            rents = tuple(int(row[c]) for c in RENT_COLUMNS)
            if price <= 0 or cost <= 0 or price % 2 or any(r <= 0 for r in rents) or any(a >= b for a,b in zip(rents,rents[1:])):
                raise ValueError(f"Invalid deed data for {name}")
            streets[tile] = (name, group, price, rents, cost)
    if set(streets) != set(STREET_NAMES):
        raise ValueError("CSV must contain exactly the 22 Classic US streets")
    return streets


def make_board() -> list[Space]:
    board = [Space(f"Unspecified {i}") for i in range(40)]
    for i, (name, group, price, rents, cost) in load_street_data().items():
        board[i] = Space(name, "street", group, price, rents, cost)
    for i, name in {5:"Reading Railroad",15:"Pennsylvania Railroad",25:"B. & O. Railroad",35:"Short Line"}.items():
        board[i] = Space(name, "railroad", "Railroads", 200)
    for i, name in {12:"Electric Company",28:"Water Works"}.items():
        board[i] = Space(name, "utility", "Utilities", 150)
    for i, name, kind, tax in [(0,"GO","go",0),(4,"Income Tax","tax",200),
        (10,"Jail / Just Visiting","jail",0),(20,"Free Parking","parking",0),
        (30,"Go To Jail","go_to_jail",0),(38,"Luxury Tax","tax",100)]:
        board[i] = Space(name, kind, tax=tax)
    for i in (2,17,33): board[i] = Space("Community Chest", "chest")
    for i in (7,22,36): board[i] = Space("Chance", "chance")
    assert len(board) == 40 and not any(x.name.startswith("Unspecified") for x in board)
    assert sum(x.kind in ("street","railroad","utility") for x in board) == 28
    return board

CHANCE_CARDS = [
    "go", "illinois", "st_charles", "nearest_utility", "nearest_rail", "nearest_rail",
    "dividend", "jail_free", "back_three", "jail", "street_repairs", "speeding",
    "reading", "boardwalk", "chairman", "building_loan",
]
CHEST_CARDS = [
    "go", "bank_error", "doctor", "stock", "jail_free", "jail", "holiday",
    "tax_refund", "birthday", "life_insurance", "hospital", "school",
    "consultancy", "street_repairs", "beauty", "inheritance",
]


# STRATEGIES

class Strategy:
    name = "Base"

    def wants_to_buy(self, game, p, space) -> bool:
        raise NotImplementedError

    def wants_to_build(self, game, p) -> bool:
        return True

    def allows_acquisition(self, space):
        """Category eligibility only, independent of current price or random choice."""
        return True

    def allows_development(self, space):
        return True

    def trade_reserve(self, p):
        return p.build_reserve

    def unmortgage_reserve(self, p):
        return p.build_reserve + 250

    def jail_action(self, game, p):
        # All fixed bots use the same explicit early/late rule unless overridden.
        unowned = sum(game.board[i].owner is None for i in game.ownable)
        if unowned / len(game.ownable) >= JAIL_EARLY_UNOWNED_FRACTION:
            if p.jail_cards:
                return "card"
            if p.cash >= JAIL_FINE:
                return "pay"
        return "roll"

    def auction_ceiling(self, game, p, space):
        if not self.wants_to_buy(game, p, space):
            return 0
        reserve = p.reserve if self.name == "Reserve Bot" else 0
        # Fixed, transparent willingness to pay; not an optimal valuation.
        return max(0, min(p.cash - reserve, space.price))

    def accepts_trade(self, game, p, incoming, outgoing, cash_delta):
        if incoming is not None and not self.allows_acquisition(game.board[incoming]):
            return False
        fee = (game.mortgage_interest(game.board[incoming])
               if incoming is not None and game.board[incoming].mortgaged else 0)
        return (p.cash + cash_delta - fee >= self.trade_reserve(p)
                and game.trade_gain(p, incoming, outgoing, cash_delta) >= 0)


class AllIn(Strategy):
    """Buys any property it can afford."""
    name = "All-In"

    def wants_to_buy(self, game, p, space):
        return True

    def trade_reserve(self, p):
        return 0

    def unmortgage_reserve(self, p):
        return 0


class RailroadTycoon(Strategy):
    """Buys only railroads."""
    name = "Railroad Tycoon"

    def allows_acquisition(self, space):
        return space.kind == "railroad"

    def wants_to_buy(self, game, p, space):
        return self.allows_acquisition(space)

    def allows_development(self, space):
        return False


class Diehard(Strategy):
    """Buys only properties in the chosen color group(s)."""
    def __init__(self, colors=None):
        self.colors = tuple(colors or DIEHARD_COLORS)   # read setting at run time
        self.name = "Diehard"

    def allows_acquisition(self, space):
        return space.kind == "street" and space.group in self.colors

    def wants_to_buy(self, game, p, space):
        return self.allows_acquisition(space)

    def allows_development(self, space):
        return self.allows_acquisition(space)


class CoinFlip(Strategy):
    """Random legal-action policy through the Phase 3 decision hooks."""
    name = "Coin Flip"

    def wants_to_buy(self, game, p, space):
        return game.rng.random() < 0.5

    def wants_to_build(self, game, p):
        return game.rng.random() < 0.5

    def accepts_trade(self, game, p, incoming, outgoing, cash_delta):
        return (super().accepts_trade(game,p,incoming,outgoing,cash_delta)
                and game.rng.random() < 0.5)


class LearningStrategy(Strategy):
    """Marker for an externally controlled player. No heuristic fallback."""
    name = "Learning Agent"


class ReserveBot(Strategy):
    """Matt's original AI: buys anything while keeping a cash reserve."""
    name = "Reserve Bot"

    def wants_to_buy(self, game, p, space):
        return p.cash - space.price >= p.reserve

    def auction_ceiling(self, game, p, space):
        # A deed declined at face value may still be affordable at auction.
        return max(0, min(p.cash - p.reserve, space.price))


class NeverBuy(Strategy):
    """Movement-only benchmark; never voluntarily buys or builds."""
    name = "Never Buy"

    def allows_acquisition(self, space):
        return False

    def wants_to_buy(self, game, p, space):
        return False

    def wants_to_build(self, game, p):
        return False

    def jail_action(self, game, p):
        return "roll"  # matches the existing movement Markov chain


def make_strategy(name):
    table = {"All-In": AllIn, "Railroad Tycoon": RailroadTycoon, "Diehard": Diehard,
             "Coin Flip": CoinFlip, "Reserve Bot": ReserveBot, "Never Buy": NeverBuy,
             "Learning Agent": LearningStrategy}
    return table[name]()


# PLAYERS

@dataclass
class Player:
    id: int
    name: str
    cash: int = STARTING_CASH
    position: int = 0
    properties: set[int] = field(default_factory=set)
    jailed: bool = False
    jail_attempts: int = 0
    jail_cards: list[str] = field(default_factory=list)
    bankrupt: bool = False
    reserve: int = PURCHASE_RESERVE      # Backup money AI prefers not to spend on purchases
    build_reserve: int = DEVELOPMENT_RESERVE
    strategy: Strategy = field(default_factory=AllIn)


# PHASE 3: ACTIONS AND DECISION CONTEXT
# Action descriptors are immutable; property indices are absolute board indices.
# In a trade, primary is the actor's outgoing deed, secondary the incoming deed;
# positive cash means the actor pays the partner. -1 represents absence.
@dataclass(frozen=True)
class Action:
    kind: str
    primary: int = -1
    secondary: int = -1
    partner: int = 0
    cash: int = 0


@dataclass(frozen=True)
class DecisionContext:
    phase: str
    property_index: int = -1
    other_property: int = -1
    partner: int = 0
    amount: int = 0
    remaining: int = 0
    builds: int = 0
    touched: tuple = ()
    reason: str = ""


ACTION_KINDS = ("buy", "decline", "bid", "stop", "build", "mortgage",
    "unmortgage", "sell_building", "sell_group", "jail_pay", "jail_roll",
    "jail_card_chance", "jail_card_chest", "propose_trade", "accept", "reject",
    "scarcity_build", "keep_mortgage", "redeem_inherited")
DECISION_PHASES = ("purchase", "auction", "management", "liquidation", "jail",
    "trade_propose", "trade_accept", "scarcity", "inheritance", "terminal")


# GAME

class MonopolyGame:
    def __init__(self, strategies=None, seed=RANDOM_SEED,
                 save_log=False, print_events=False):
        # strategies: list of strategy names, one per seat (seat 1 moves first)
        if strategies is None:
            strategies = STRATEGY_LINEUP
        n_players = len(strategies)
        if not 2 <= n_players <= 8:
            raise ValueError("Number of players must be between 2 and 8")
        self.seed = seed
        self.save_log = save_log
        self.print_events = print_events
        self.rng = random.Random(seed)
        self.board = make_board()
        # Every player gets the same reserves, so only the strategy differs.
        self.players = [
            Player(i + 1, f"{name} (seat {i + 1})", strategy=make_strategy(name))
            for i, name in enumerate(strategies)
        ]
        # Counters for checking the Markov chain (Check 1) and 14.3 rent (Check 2)
        self.landings = [0] * 41               # index 40 = In Jail
        self.rent_collected = [0] * 40
        self.rent_owed = [0] * 40              # total rent charged on each property
        self.rent_landings = [0] * 40          # opponent landings that triggered rent
        self.exposure_turns = [0] * 40         # opponent turns while owned and unmortgaged
        self.exposure_value = [0] * 40         # sum of nominal rent over those turns
        self.ownable = [i for i, sp in enumerate(self.board)
                        if sp.kind in ("street", "railroad", "utility")]
        self.round = 0
        self.current_turn = 0
        self.doubles_streak = 0
        self.last_dice = 0
        self.decision_callback = None
        self.decision_counts = Counter()
        self.action_counts = Counter()
        self.learning_metrics = Counter()  # only Learning Agent; not part of its reward
        self.house_supply = 32
        self.hotel_supply = 12
        self.log_lines = []
        self.chance = CHANCE_CARDS.copy()
        self.chest = CHEST_CARDS.copy()
        self.rng.shuffle(self.chance)
        self.rng.shuffle(self.chest)
        self.groups = {}
        for index, space in enumerate(self.board):
            if space.kind == "street":
                self.groups.setdefault(space.group, []).append(index)

    @staticmethod
    def controlled(p):
        return isinstance(p.strategy, (CoinFlip, LearningStrategy))

    def choose(self, p, context, actions):
        """One actual decision, with no speculative calls to an agent."""
        actions = tuple(actions)
        if not actions or len(actions) > MDP_MAX_ACTIONS or len(set(actions)) != len(actions):
            raise RuntimeError(f"Invalid legal action set: {context.phase}")
        if isinstance(p.strategy, LearningStrategy):
            if self.decision_callback is None:
                raise RuntimeError("Learning Agent requires MonopolyEnv or a decision callback")
            selected = self.decision_callback(self, p, context, actions)
        elif isinstance(p.strategy, CoinFlip):
            # Binary stop/continue, then uniform conditional choice for management
            # and trade proposals. Other finite menus are uniformly randomized.
            stop = next((a for a in actions if a.kind == "stop"), None)
            if stop is not None and len(actions) > 1:
                selected = stop if self.rng.random() < .5 else self.rng.choice([a for a in actions if a != stop])
            else:
                selected = self.rng.choice(actions)
        else:
            raise RuntimeError("choose() is reserved for controlled policies")
        if selected not in actions:
            raise ValueError(f"Illegal action {selected!r} in {context.phase}")
        self.decision_counts[(p.strategy.name, context.phase)] += 1
        self.action_counts[(p.strategy.name, selected.kind)] += 1
        return selected

    def bid_actions(self, p, i):
        price = self.board[i].price
        # Include an affordable cash ceiling when it lies between grid points.
        amounts = {0, AUCTION_OPENING_BID, min(p.cash, int(price*max(MDP_AUCTION_FRACTIONS)))}
        amounts.update(int(price*f) for f in MDP_AUCTION_FRACTIONS)
        return [Action("bid", i, cash=x) for x in sorted(amounts)
                if x == 0 or AUCTION_OPENING_BID <= x <= p.cash]

    def legal_builds(self, p):
        return [i for i in sorted(p.properties) if self.board[i].kind == "street"
                and self.group_is_buildable(p,self.board[i].group)
                and self.board[i].buildings < 5
                and self.board[i].buildings == min(self.board[j].buildings for j in self.groups[self.board[i].group])
                and p.cash >= self.board[i].build_cost
                and (self.hotel_supply > 0 if self.board[i].buildings == 4 else self.house_supply > 0)]

    def legal_liquidation(self, p):
        actions = []
        for i in sorted(p.properties):
            s = self.board[i]
            if not s.mortgaged and (s.kind != "street" or not any(self.board[j].buildings for j in self.groups[s.group])):
                actions.append(Action("mortgage",i))
            if s.kind == "street" and s.buildings and s.buildings == max(self.board[j].buildings for j in self.groups[s.group]):
                if s.buildings < 5 or self.house_supply >= 4:
                    actions.append(Action("sell_building",i))
                elif i == min(j for j in self.groups[s.group] if self.board[j].buildings == 5):
                    actions.append(Action("sell_group",i))
        return actions

    def apply_asset_action(self,p,a):
        if a.kind == "mortgage": return self.mortgage_deed(p,a.primary)
        if a.kind == "unmortgage": return self.unmortgage_deed(p,a.primary)
        if a.kind == "sell_group": return self.sell_group_buildings(p,self.board[a.primary].group)
        if a.kind == "sell_building": return self.sell_building_at(p,a.primary)
        if a.kind == "build": return self.buy_one_building(p, a.primary)
        raise ValueError(f"Unknown asset action {a}")

    def controlled_invest(self,p):
        # Cap decisions and prevent mortgage/unmortgage cycles within a single phase.
        touched = set()
        builds = 0
        for step in range(MDP_MANAGEMENT_LIMIT):
            if p.bankrupt or len(self.active()) <= 1: return
            actions = [Action("stop")]
            actions += [a for a in self.legal_liquidation(p) if a.kind != "mortgage" or a.primary not in touched]
            actions += [Action("unmortgage",i) for i in sorted(p.properties)
                        if self.board[i].mortgaged and i not in touched
                        and p.cash >= self.mortgage_value(self.board[i])+self.mortgage_interest(self.board[i])]
            if builds < MAX_BUILDS_PER_TURN:
                actions += [Action("build",i) for i in self.legal_builds(p)]
            if len(actions) == 1: return
            a = self.choose(p,DecisionContext("management",remaining=MDP_MANAGEMENT_LIMIT-step,
                            builds=builds,touched=tuple(sorted(touched))),actions)
            if a.kind == "stop": return
            if not self.apply_asset_action(p,a): raise RuntimeError(f"Masked asset action failed: {a}")
            if a.kind in ("mortgage","unmortgage"): touched.add(a.primary)
            if a.kind == "build": builds += 1

    def log(self, text):
        # Avoid collecting hundreds of thousands of log lines during batch runs.
        if not self.save_log and not self.print_events:
            return
        line = f"[Round {self.round:>4}] {text}"
        if self.save_log:
            self.log_lines.append(line)
        if self.print_events:
            print(line)

    def active(self):
        return [p for p in self.players if not p.bankrupt]

    def player_by_id(self, pid):
        return self.players[pid - 1]

    def has_group(self, p, group):
        return all(self.board[i].owner == p.id for i in self.groups[group])

    def group_is_buildable(self, p, group):
        return self.has_group(p, group) and all(
            not self.board[i].mortgaged for i in self.groups[group]
        )

    @staticmethod
    def mortgage_value(s):
        return s.price // 2

    @staticmethod
    def mortgage_interest(s):
        return (s.price // 2 + 9) // 10  # round up to whole dollar

    def net_worth(self, p):
        """Book-value equity: face value + development cost minus mortgage principal."""
        return p.cash + sum(self.board[i].price + self.board[i].buildings * self.board[i].build_cost
            - (self.mortgage_value(self.board[i]) if self.board[i].mortgaged else 0)
            for i in p.properties)

    def liquidation_value(self, p):
        """Cash potentially raised from the bank, excluding trade values."""
        return p.cash + sum((0 if self.board[i].mortgaged else self.mortgage_value(self.board[i]))
                            + self.board[i].buildings * self.board[i].build_cost // 2
                            for i in p.properties)

    def assert_invariants(self):
        assert 0 <= self.house_supply <= 32 and 0 <= self.hotel_supply <= 12
        assert self.house_supply + sum(s.buildings for s in self.board if 0 < s.buildings < 5) == 32
        assert self.hotel_supply + sum(s.buildings == 5 for s in self.board) == 12
        for p in self.players:
            assert p.cash >= 0 and 0 <= p.position < 40
            assert p.properties == {i for i,s in enumerate(self.board) if s.owner == p.id}
            if p.bankrupt: assert not p.properties and not p.jail_cards and p.cash == 0
            if p.jailed: assert p.position == 10 and 0 <= p.jail_attempts <= 2
        for s in self.board:
            assert 0 <= s.buildings <= 5
            if s.owner is None: assert not s.mortgaged and not s.buildings
            if s.owner is not None: assert not self.player_by_id(s.owner).bankrupt
            if s.buildings: assert s.kind == "street" and not s.mortgaged
        for group, indices in self.groups.items():
            levels = [self.board[i].buildings for i in indices]
            if max(levels):
                assert max(levels) - min(levels) <= 1
                assert len({self.board[i].owner for i in indices}) == 1
                assert not any(self.board[i].mortgaged for i in indices)
        for kind, deck, original in [("chance",self.chance,CHANCE_CARDS),("chest",self.chest,CHEST_CARDS)]:
            assert Counter(deck + ["jail_free" for p in self.players for c in p.jail_cards if c == kind]) == Counter(original)

    def record_step(self, p):
        """Count where a player ends up after one roll (one step of the Markov chain).
        Counted even if this landing bankrupted the player, so expensive squares are not
        undercounted."""
        self.landings[IN_JAIL_INDEX if p.jailed else p.position] += 1

    def nominal_rent(self, s):
        """Rent level used for the 14.3 prediction. Utilities return the dice multiplier."""
        owner = self.player_by_id(s.owner)
        if s.kind == "street":
            if s.buildings:
                return s.rents[s.buildings]
            return s.rents[0] * (2 if self.has_group(owner, s.group) else 1)
        if s.kind == "railroad":
            count = sum(self.board[i].owner == owner.id for i in (5, 15, 25, 35))
            return 25 * (2 ** (count - 1))
        count = sum(self.board[i].owner == owner.id for i in (12, 28))
        return 10 if count == 2 else 4

    def record_exposure(self, p):
        """At the start of p's turn, note every property p could owe rent on."""
        for i in self.ownable:
            s = self.board[i]
            if s.owner is not None and s.owner != p.id and not s.mortgaged:
                self.exposure_turns[i] += 1
                self.exposure_value[i] += self.nominal_rent(s)

    def roll(self):
        a, b = self.rng.randint(1, 6), self.rng.randint(1, 6)
        return a + b, a == b

    def move_to(self, p, dest, collect_go=True):
        if collect_go and dest < p.position:
            p.cash += GO_SALARY
            self.log(f"{p.name} passed GO (+${GO_SALARY}).")
        p.position = dest
        self.log(f"{p.name} arrives at {self.board[dest].name}.")

    def move_steps(self, p, steps):
        if steps >= 0:
            if p.position + steps >= len(self.board):
                p.cash += GO_SALARY
                self.log(f"{p.name} passed GO (+${GO_SALARY}).")
        p.position = (p.position + steps) % len(self.board)
        self.log(f"{p.name} lands on {self.board[p.position].name}.")

    def send_to_jail(self, p):
        p.position = 10
        p.jailed = True
        p.jail_attempts = 0
        self.log(f"{p.name} goes to JAIL.")

    def current_rent(self, s, dice_sum, multiplier=1):
        if s.mortgaged:
            return 0
        owner = self.player_by_id(s.owner)
        if s.kind == "street":
            if s.buildings:
                amount = s.rents[s.buildings]
            else:
                amount = s.rents[0] * (2 if self.has_group(owner, s.group) else 1)
        elif s.kind == "railroad":
            count = sum(self.board[i].owner == owner.id for i in (5, 15, 25, 35))
            amount = 25 * (2 ** (count - 1))
        elif s.kind == "utility":
            count = sum(self.board[i].owner == owner.id for i in (12, 28))
            amount = dice_sum * (10 if count == 2 else 4)
        else:
            amount = 0
        return int(amount * multiplier)

    # MONEY / BANKRUPTCY

    def sell_group_buildings(self, p, group):
        """Sell all buildings in one color group when hotel conversions are blocked."""
        if not self.has_group(p, group): return False
        indices = self.groups[group]
        if not any(self.board[i].buildings for i in indices): return False
        for i in indices:
            s = self.board[i]
            if s.buildings == 5: self.hotel_supply += 1
            else: self.house_supply += s.buildings
            p.cash += s.buildings * s.build_cost // 2
            s.buildings = 0
        return True

    def sell_one_building(self, p):
        candidates = []
        blocked_groups = []
        for group, indices in self.groups.items():
            if not self.has_group(p, group): continue
            max_build = max(self.board[i].buildings for i in indices)
            if max_build == 5 and self.house_supply < 4:
                blocked_groups.append(group)
            for i in indices:
                s = self.board[i]
                if s.buildings != max_build or s.buildings == 0: continue
                if s.buildings == 5 and self.house_supply < 4: continue
                candidates.append(i)
        if not candidates:
            return bool(blocked_groups) and self.sell_group_buildings(p, blocked_groups[0])
        i = max(candidates, key=lambda i: (self.board[i].build_cost, -i))
        return self.sell_building_at(p,i)

    def sell_building_at(self,p,i):
        s = self.board[i]
        if (p.bankrupt or s.owner != p.id or s.kind != "street" or not s.buildings
                or s.buildings != max(self.board[j].buildings for j in self.groups[s.group])
                or (s.buildings == 5 and self.house_supply < 4)):
            return False
        if s.buildings == 5:
            s.buildings = 4
            self.hotel_supply += 1
            self.house_supply -= 4
        else:
            s.buildings -= 1
            self.house_supply += 1
        p.cash += s.build_cost // 2
        self.log(f"{p.name} sells one building on {s.name} for ${s.build_cost // 2}.")
        return True

    def mortgage_deed(self, p, i):
        s = self.board[i]
        if p.bankrupt or s.owner != p.id or s.mortgaged: return False
        if s.kind == "street" and any(self.board[j].buildings for j in self.groups[s.group]): return False
        s.mortgaged = True
        p.cash += self.mortgage_value(s)
        self.log(f"{p.name} mortgages {s.name}.")
        return True

    def mortgage_one(self, p):
        for i in sorted(p.properties, key=lambda i: (self.board[i].price, i)):
            if self.mortgage_deed(p, i): return True
        return False

    def unmortgage_deed(self, p, i):
        s = self.board[i]
        fee = self.mortgage_value(s) + self.mortgage_interest(s)
        if p.bankrupt or s.owner != p.id or not s.mortgaged or p.cash < fee: return False
        p.cash -= fee
        s.mortgaged = False
        return True

    def liquidate_for(self, p, amount, creditor=None, reason="payment"):
        if self.controlled(p):
            while p.cash < amount:
                actions = self.legal_liquidation(p)
                if not actions: break
                a = self.choose(p,DecisionContext("liquidation",property_index=p.position,
                            partner=creditor.id if creditor else 0,amount=amount,reason=reason),actions)
                if not self.apply_asset_action(p,a): raise RuntimeError("Legal liquidation failed")
            return
        while p.cash < amount and self.sell_one_building(p): pass
        while p.cash < amount and self.mortgage_one(p): pass

    def bankrupt(self, p, creditor=None):
        """Return bank debts to auction; transfer player debts and charge mortgage fees."""
        if p.bankrupt: return 0
        self.log(f"BANKRUPTCY: {p.name} cannot pay and is eliminated.")
        for group in self.groups:
            self.sell_group_buildings(p, group)
        deeds = sorted(p.properties)
        cards = list(p.jail_cards)
        cash = p.cash
        p.bankrupt = True
        p.cash = 0
        p.properties.clear()
        p.jail_cards.clear()
        p.jailed = False
        p.jail_attempts = 0
        if creditor is not None and not creditor.bankrupt:
            creditor.cash += cash
            for i in deeds:
                self.board[i].owner = creditor.id
                creditor.properties.add(i)
                if isinstance(creditor.strategy, LearningStrategy):
                    self.learning_metrics[("acquired_inheritance",self.board[i].group)] += 1
            creditor.jail_cards.extend(cards)
            # Fixed policy keeps inherited mortgages and pays the immediate 10% fee.
            if self.controlled(creditor):
                for i in deeds:
                    if creditor.bankrupt or not self.board[i].mortgaged: continue
                    s = self.board[i]; fee = self.mortgage_interest(s)
                    cost = self.mortgage_value(s)+fee
                    actions = [Action("keep_mortgage",i,cash=fee)]
                    if creditor.cash >= cost: actions.append(Action("redeem_inherited",i,cash=cost))
                    a = self.choose(creditor,DecisionContext("inheritance",property_index=i,amount=fee),actions)
                    if a.kind == "redeem_inherited": self.unmortgage_deed(creditor,i)
                    else: self.charge(creditor,fee,reason="inherited mortgage interest")
            else:
                interest = sum(self.mortgage_interest(self.board[i]) for i in deeds if self.board[i].mortgaged)
                if interest: self.charge(creditor, interest, reason="inherited mortgage interest")
        else:
            for i in deeds:
                self.board[i].owner = None
                self.board[i].mortgaged = False
            for kind in cards: self.return_jail_card(kind)
            if AUCTIONS_ON:
                for i in deeds: self.auction(i)
        return cash

    def charge(self, p, amount, creditor=None, reason="payment"):
        """Return cash paid (not the value of any deeds transferred)."""
        amount = int(amount)
        if amount <= 0 or p.bankrupt: return 0
        self.liquidate_for(p, amount, creditor, reason)
        if p.cash < amount:
            return self.bankrupt(p, creditor)
        p.cash -= amount
        if creditor is not None and not creditor.bankrupt: creditor.cash += amount
        self.log(f"{p.name} pays ${amount} ({reason}).")
        return amount

    def give_money(self, p, amount, reason):
        if not p.bankrupt:
            p.cash += amount
            self.log(f"{p.name} receives ${amount} ({reason}).")

    # BUYING AND BUILDING
    def buy_deed(self, p, i, amount, via="purchase"):
        s = self.board[i]
        if p.bankrupt or s.owner is not None or p.cash < amount:
            return False
        p.cash -= amount
        s.owner = p.id
        p.properties.add(i)
        if isinstance(p.strategy, LearningStrategy):
            self.learning_metrics[("acquired_"+via,s.group)] += 1
            self.learning_metrics[("acquisition_cost",s.group)] += amount
            if via == "auction":
                self.learning_metrics[("auction_price_minus_face",s.group)] += amount-s.price
        self.log(f"{p.name} buys {s.name} for ${amount} ({via}).")
        return True

    def auction(self, i):
        """Proxy ascending auction: fixed maximum bids, $10 start, $1 increments.
        All active players, including the decliner, are eligible. This is the
        outcome-equivalent shortcut for fixed private ceilings, not live bidding.
        """
        s = self.board[i]
        if s.owner is not None: return False
        bids = []
        for p in self.active():
            ceiling = (self.choose(p,DecisionContext("auction",property_index=i,amount=s.price),
                                   self.bid_actions(p,i)).cash if self.controlled(p)
                       else p.strategy.auction_ceiling(self,p,s))
            bids.append((ceiling,self.rng.random(),p.id))
        bids = sorted((x for x in bids if x[0] >= AUCTION_OPENING_BID), reverse=True)
        if not bids: return False
        highest, _, pid = bids[0]
        price = min(highest, max(AUCTION_OPENING_BID, bids[1][0] + 1 if len(bids)>1 else 0))
        return self.buy_deed(self.player_by_id(pid), i, price, via="auction")

    def building_choices(self, p):
        choices = []
        for group, indices in self.groups.items():
            if not self.group_is_buildable(p, group): continue
            low = min(self.board[i].buildings for i in indices)
            for i in indices:
                s = self.board[i]
                if not p.strategy.allows_development(s): continue
                if s.buildings != low or s.buildings == 5: continue
                if s.buildings == 4 and self.hotel_supply <= 0: continue
                if s.buildings < 4 and self.house_supply <= 0: continue
                reserve = 0 if p.strategy.name == "All-In" else p.build_reserve
                if p.cash - s.build_cost < reserve: continue
                gain = s.rents[s.buildings+1] - (s.rents[s.buildings] if s.buildings else 2*s.rents[0])
                choices.append((gain/s.build_cost, -i, i))
        return sorted(choices, reverse=True)

    def place_building(self, p, i, price=None):
        s = self.board[i]
        price = s.build_cost if price is None else price
        if p.bankrupt or s.kind != "street" or not self.group_is_buildable(p,s.group): return False
        if s.buildings >= 5 or s.buildings != min(self.board[j].buildings for j in self.groups[s.group]): return False
        if price < 0 or p.cash < price: return False
        if s.buildings == 4:
            if self.hotel_supply <= 0: return False
            self.hotel_supply -= 1
            self.house_supply += 4
        else:
            if self.house_supply <= 0: return False
            self.house_supply -= 1
        p.cash -= price
        s.buildings += 1
        if isinstance(p.strategy, LearningStrategy):
            self.learning_metrics[("built_level_"+str(s.buildings),s.group)] += 1
            self.learning_metrics[("building_cost",s.group)] += price
        self.log(f"{p.name} develops {s.name} to level {s.buildings} for ${price}.")
        return True

    def buy_one_building(self, p, selected=None):
        if selected is None:
            choices = self.building_choices(p)
            if not choices: return False
            i = choices[0][2]
        else:
            i = selected
            if i not in self.legal_builds(p): return False
        hotel = self.board[i].buildings == 4
        supply = self.hotel_supply if hotel else self.house_supply
        # Collect each bot's immediate demand for the final scarce unit. This is
        # a bounded proxy for simultaneous demand, not unlimited open negotiation.
        if supply == 1:
            bids = [(self.board[i].build_cost, self.rng.random(), p.id, i)]
            for other in self.active():
                if other.id == p.id: continue
                if self.controlled(other):
                    options = [Action("scarcity_build",j,cash=self.board[j].build_cost) for j in self.legal_builds(other)
                               if (self.board[j].buildings == 4) == hotel]
                    if not options: continue
                    a = self.choose(other,DecisionContext("scarcity",property_index=i,partner=p.id,
                                            amount=self.board[i].build_cost),[Action("stop")]+options)
                    if a.kind == "stop": continue
                    j = a.primary
                else:
                    if not other.strategy.wants_to_build(self,other): continue
                    options = [c for c in self.building_choices(other) if (self.board[c[2]].buildings == 4) == hotel]
                    if not options: continue
                    j = options[0][2]
                bids.append((self.board[j].build_cost, self.rng.random(), other.id, j))
            if len(bids)>1:
                bids.sort(reverse=True)
                ceiling, _, pid, j = bids[0]
                price = min(ceiling, max(AUCTION_OPENING_BID,bids[1][0]+1))
                return self.place_building(self.player_by_id(pid),j,price)
        return self.place_building(p,i)

    def invest(self, p):
        if p.bankrupt: return
        if self.controlled(p): return self.controlled_invest(p)
        if not p.strategy.wants_to_build(self,p): return
        for i in sorted(p.properties, key=lambda i:(self.board[i].price,i)):
            s = self.board[i]
            fee = self.mortgage_value(s)+self.mortgage_interest(s)
            if s.mortgaged and p.cash-fee >= p.strategy.unmortgage_reserve(p):
                self.unmortgage_deed(p,i)
        for _ in range(MAX_BUILDS_PER_TURN):
            if not self.buy_one_building(p): break

    def tradeable(self, i):
        s = self.board[i]
        return s.owner is not None and (s.kind != "street" or not any(self.board[j].buildings for j in self.groups[s.group]))

    def portfolio_value(self, deeds):
        """Bot-only valuation: face equity plus heuristic set-completion premium."""
        groups = {**self.groups, "Railroads": (5,15,25,35), "Utilities": (12,28)}
        value = 0.0
        for group, members in groups.items():
            owned = [i for i in members if i in deeds]
            bonus = TRADE_GROUP_BONUS if len(owned)==len(members) else (TRADE_NEAR_GROUP_BONUS if len(owned)==len(members)-1 and len(owned)>1 else 0)
            for i in owned:
                s = self.board[i]
                value += s.price*(1+bonus) - (self.mortgage_value(s) if s.mortgaged else 0)
        return value

    def trade_gain(self, p, incoming, outgoing, cash_delta):
        new = p.properties.copy()
        if outgoing is not None: new.remove(outgoing)
        fee = 0
        if incoming is not None:
            new.add(incoming)
            if self.board[incoming].mortgaged: fee = self.mortgage_interest(self.board[incoming])
        return self.portfolio_value(new)-self.portfolio_value(p.properties)+cash_delta-fee

    def execute_trade(self, a, b, a_gives, b_gives, cash=0):
        """One deed per side at most. Positive cash means A pays B. Atomic."""
        if a.id==b.id or a.bankrupt or b.bankrupt or (a_gives is None and b_gives is None): return False
        for p,i in ((a,a_gives),(b,b_gives)):
            if i is not None and (i not in p.properties or not self.tradeable(i)): return False
        afee = self.mortgage_interest(self.board[b_gives]) if b_gives is not None and self.board[b_gives].mortgaged else 0
        bfee = self.mortgage_interest(self.board[a_gives]) if a_gives is not None and self.board[a_gives].mortgaged else 0
        if a.cash-cash-afee < 0 or b.cash+cash-bfee < 0: return False
        a.cash -= cash+afee
        b.cash += cash-bfee
        for old,new,i in ((a,b,a_gives),(b,a,b_gives)):
            if i is not None:
                old.properties.remove(i); new.properties.add(i); self.board[i].owner = new.id
                if isinstance(new.strategy, LearningStrategy):
                    self.learning_metrics[("acquired_trade",self.board[i].group)] += 1
                if isinstance(old.strategy, LearningStrategy):
                    self.learning_metrics[("traded_away",self.board[i].group)] += 1
        self.log(f"TRADE: {a.name} gives {a_gives}, receives {b_gives}, pays ${cash} to {b.name}.")
        return True

    def trade_pairs(self,p,partner):
        """All structurally legal deed pairs, including sales and purchases."""
        offered = [-1]+[i for i in sorted(p.properties) if self.tradeable(i)]
        wanted = [-1]+[i for i in sorted(partner.properties) if self.tradeable(i)]
        return [(i,j) for i in offered for j in wanted if i != -1 or j != -1]

    def trade_cash_bounds(self,p,partner,i,j):
        afee = self.mortgage_interest(self.board[j]) if j >= 0 and self.board[j].mortgaged else 0
        bfee = self.mortgage_interest(self.board[i]) if i >= 0 and self.board[i].mortgaged else 0
        lo = max(-TRADE_MAX_CASH, -partner.cash+bfee)
        hi = min(TRADE_MAX_CASH, p.cash-afee)
        return math.ceil(lo/TRADE_CASH_INCREMENT), math.floor(hi/TRADE_CASH_INCREMENT)

    def trade_candidates(self,p):
        # Sample across legal deed pairs/cash values without scoring them using
        # expected rent, portfolio gain, or literature rankings. Bounded menu.
        by_partner = []
        for other in self.active():
            if other.id == p.id: continue
            pairs = []
            for i,j in self.trade_pairs(p,other):
                lo,hi = self.trade_cash_bounds(p,other,i,j)
                if lo <= hi: pairs.append((i,j,lo,hi))
            self.rng.shuffle(pairs)
            if pairs: by_partner.append((other,pairs))
        candidates = []
        self.rng.shuffle(by_partner)
        # Round robin across trading partners, up to four cash values per pair.
        while by_partner and len(candidates) < MDP_TRADE_CANDIDATES:
            next_partners = []
            for other,pairs in by_partner:
                i,j,lo,hi = pairs.pop()
                # Neutral printed deed equity is a price anchor, not a policy
                # or filter: include fair-face, random, and zero/edge prices.
                # No learned player's portfolio valuation or rent ranking is used.
                def equity(k):
                    if k < 0: return 0
                    sp = self.board[k]
                    return sp.price - (self.mortgage_value(sp) if sp.mortgaged else 0)
                anchor = round((equity(j)-equity(i))/TRADE_CASH_INCREMENT)
                anchor = min(hi,max(lo,anchor))
                amounts = {anchor,self.rng.randint(lo,hi),min(hi,max(lo,anchor+self.rng.choice((-4,-2,2,4))))}
                if lo <= 0 <= hi: amounts.add(0)
                else: amounts.add(self.rng.choice((lo,hi)))
                for x in sorted(amounts):
                    if len(candidates) >= MDP_TRADE_CANDIDATES: break
                    candidates.append(Action("propose_trade",i,j,other.id,x*TRADE_CASH_INCREMENT))
                if pairs: next_partners.append((other,pairs))
            by_partner = next_partners
        return candidates

    def respond_to_trade(self,recipient,proposer,i,j,cash):
        # i outgoing from proposer; j incoming to proposer; cash paid by proposer.
        if self.controlled(recipient):
            ctx = DecisionContext("trade_accept",property_index=j,other_property=i,partner=proposer.id,amount=-cash)
            return self.choose(recipient,ctx,[Action("reject",j,i,proposer.id,-cash),
                        Action("accept",j,i,proposer.id,-cash)]).kind == "accept"
        return recipient.strategy.accepts_trade(self,recipient,None if i<0 else i,None if j<0 else j,cash)

    def fixed_offer_to(self,p,recipient):
        """Fixed proposer chooses a single actual offer, not a hypothetical
        sequence of accept/reject queries to the learner. Uses own heuristic only.
        """
        best = None; score = 0.0
        for i,j in self.trade_pairs(p,recipient):
            if j < 0 or not p.strategy.allows_acquisition(self.board[j]): continue
            # Same set-progress restriction as fixed Phase 2 proposers.
            if not any(self.board[k].group == self.board[j].group for k in p.properties): continue
            if i >= 0 and self.board[i].group == self.board[j].group: continue
            lo,hi = self.trade_cash_bounds(p,recipient,i,j)
            incoming = None if j<0 else j; outgoing = None if i<0 else i
            gain = self.trade_gain(p,incoming,outgoing,0)
            fee = self.mortgage_interest(self.board[j]) if self.board[j].mortgaged else 0
            hi = min(hi,math.floor((p.cash-p.strategy.trade_reserve(p)-fee)/TRADE_CASH_INCREMENT),math.floor(gain/TRADE_CASH_INCREMENT))
            if lo > hi: continue
            # Offer roughly the recipient's face equity (not its private valuation).
            value = self.board[j].price - (self.mortgage_value(self.board[j]) if self.board[j].mortgaged else 0)
            if i >= 0: value -= self.board[i].price - (self.mortgage_value(self.board[i]) if self.board[i].mortgaged else 0)
            cash = min(hi,max(lo,round(value/TRADE_CASH_INCREMENT)))*TRADE_CASH_INCREMENT
            net = gain-cash
            if net > score and p.strategy.accepts_trade(self,p,incoming,outgoing,-cash):
                score = net; best = Action("propose_trade",i,j,recipient.id,cash)
        return best,score

    def trade(self):
        players = self.active()
        if not any(self.controlled(p) for p in players): return self.fixed_trade(players)
        self.rng.shuffle(players)
        for p in players:
            if self.controlled(p):
                options = self.trade_candidates(p)
                if not options: continue
                a = self.choose(p,DecisionContext("trade_propose"),[Action("stop")]+options)
                if a.kind == "stop": continue
            else:
                offers = [self.fixed_offer_to(p,q) for q in players if q.id != p.id and self.controlled(q)]
                a,_ = max(offers,key=lambda x:x[1],default=(None,0))
                if a is None: continue
            other = self.player_by_id(a.partner)
            if self.respond_to_trade(other,p,a.primary,a.secondary,a.cash):
                if not self.execute_trade(p,other,None if a.primary<0 else a.primary,
                                           None if a.secondary<0 else a.secondary,a.cash):
                    raise RuntimeError("Legal trade failed")
                return True
        return self.fixed_trade([p for p in players if not self.controlled(p)])

    def fixed_trade(self, players):
        """Search bilateral cash purchases and one-for-one swaps + cash.
        Fixed bots value their portfolios and only accept nonnegative gains.
        One executed trade per window. No multi-deed or jail-card exchanges.
        """
        players = list(players)
        self.rng.shuffle(players)
        best = None
        best_score = 0.0
        for a in players:
            for b in players:
                if a.id==b.id: continue
                offered = [None]+[i for i in sorted(a.properties) if self.tradeable(i)]
                wanted = [i for i in sorted(b.properties) if self.tradeable(i)]
                # Fast filter: only propose acquisitions that improve set progress.
                for j in wanted:
                    if not a.strategy.allows_acquisition(self.board[j]): continue
                    group = self.board[j].group
                    if not any(self.board[k].group == group for k in a.properties): continue
                    for i in offered:
                        if i is not None and self.board[i].group == group: continue
                        if i is not None and not b.strategy.allows_acquisition(self.board[i]): continue
                        av = self.trade_gain(a,j,i,0); bv = self.trade_gain(b,i,j,0)
                        # Cash interval satisfying both players, capped and discretized.
                        afee = self.mortgage_interest(self.board[j]) if self.board[j].mortgaged else 0
                        bfee = self.mortgage_interest(self.board[i]) if i is not None and self.board[i].mortgaged else 0
                        lower = max(-TRADE_MAX_CASH, -bv, -b.cash+b.strategy.trade_reserve(b)+bfee)
                        upper = min(TRADE_MAX_CASH, av, a.cash-a.strategy.trade_reserve(a)-afee)
                        if lower>upper or av+bv<=0: continue
                        lo = math.ceil(lower/TRADE_CASH_INCREMENT)*TRADE_CASH_INCREMENT
                        hi = math.floor(upper/TRADE_CASH_INCREMENT)*TRADE_CASH_INCREMENT
                        if lo>hi: continue
                        cash = (lo+hi)//(2*TRADE_CASH_INCREMENT)*TRADE_CASH_INCREMENT
                        # Prioritize the largest combined gain among accepted offers.
                        # This is a fixed bot heuristic, not a learned strategy.
                        if a.cash-cash-afee < 0 or b.cash+cash-bfee < 0: continue
                        if av+bv > best_score and a.strategy.accepts_trade(self,a,j,i,-cash) and b.strategy.accepts_trade(self,b,i,j,cash):
                            best_score = av+bv
                            best = (a,b,i,j,cash)
        return self.execute_trade(*best) if best else False

    # BOARD / CARDS
    def return_jail_card(self, which):
        (self.chance if which == "chance" else self.chest).append("jail_free")

    def draw_card(self, p, kind):
        deck = self.chance if kind == "chance" else self.chest
        card = deck.pop(0)
        if card != "jail_free":
            deck.append(card)
        self.log(f"{p.name} draws {kind.upper()}: {card.replace('_', ' ')}.")
        if card == "jail_free":
            p.jail_cards.append(kind)
        elif card == "jail":
            self.send_to_jail(p)
        elif card in ("go", "illinois", "st_charles", "reading", "boardwalk"):
            destinations = {"go": 0, "illinois": 24, "st_charles": 11,
                            "reading": 5, "boardwalk": 39}
            self.move_to(p, destinations[card], collect_go=True)
            self.land(p, 7)
        elif card in ("nearest_rail", "nearest_utility"):
            targets = (5, 15, 25, 35) if card == "nearest_rail" else (12, 28)
            dest = next((i for i in targets if i > p.position), targets[0])
            self.move_to(p, dest)
            self.land(p, 7, rent_multiplier=2 if card == "nearest_rail" else 1,
                      utility_special=(card == "nearest_utility"))
        elif card == "back_three":
            self.move_steps(p, -3)
            self.land(p, 7)
        elif card in ("dividend", "building_loan", "bank_error", "stock", "holiday",
                      "tax_refund", "life_insurance", "consultancy", "beauty", "inheritance"):
            values = {"dividend": 50, "building_loan": 150, "bank_error": 200,
                      "stock": 50, "holiday": 100, "tax_refund": 20, "life_insurance": 100,
                      "consultancy": 25, "beauty": 10, "inheritance": 100}
            self.give_money(p, values[card], card.replace("_", " "))
        elif card in ("doctor", "hospital", "school", "speeding"):
            values = {"doctor": 50, "hospital": 100, "school": 50, "speeding": 15}
            self.charge(p, values[card], reason=card)
        elif card == "street_repairs":
            homes = sum(self.board[i].buildings for i in p.properties
                        if self.board[i].kind == "street" and self.board[i].buildings < 5)
            hotels = sum(self.board[i].buildings == 5 for i in p.properties
                         if self.board[i].kind == "street")
            per_house, per_hotel = (25, 100) if kind == "chance" else (40, 115)
            self.charge(p, homes * per_house + hotels * per_hotel, reason="repairs")
        elif card in ("birthday", "chairman"):
            for other in self.active():
                if other.id == p.id or p.bankrupt or other.bankrupt:
                    continue
                if card == "birthday":
                    self.charge(other, 10, p, "birthday gift")
                else:
                    self.charge(p, 50, other, "chairman fee")

    def land(self, p, dice_sum, rent_multiplier=1, utility_special=False):
        if p.bankrupt:
            return
        s = self.board[p.position]
        if s.kind == "tax":
            self.charge(p, s.tax, reason=s.name)
        elif s.kind == "go_to_jail":
            self.send_to_jail(p)
        elif s.kind in ("chance", "chest"):
            self.draw_card(p, s.kind)
        elif s.kind in ("street", "railroad", "utility"):
            if s.owner is None:
                if self.controlled(p) and p.cash >= s.price:
                    a = self.choose(p,DecisionContext("purchase",property_index=p.position,amount=s.price),
                                    [Action("buy",p.position,cash=s.price),Action("decline",p.position)])
                    buy = a.kind == "buy"
                else:
                    buy = p.cash >= s.price and p.strategy.wants_to_buy(self,p,s)
                if buy:
                    self.buy_deed(p, p.position, s.price)
                elif AUCTIONS_ON:
                    self.auction(p.position)
            elif s.owner != p.id and not s.mortgaged:
                amount = self.current_rent(s, dice_sum, rent_multiplier)
                if utility_special:
                    amount = 10 * self.roll()[0]
                self.rent_owed[p.position] += amount
                self.rent_landings[p.position] += 1
                creditor=self.player_by_id(s.owner)
                paid=self.charge(p,amount,creditor,f"rent: {s.name}")
                self.rent_collected[p.position] += paid
                if isinstance(p.strategy,LearningStrategy): self.learning_metrics[("rent_paid",s.group)] += paid
                if isinstance(creditor.strategy,LearningStrategy): self.learning_metrics[("rent_received",s.group)] += paid

    # TURNS
    def take_turn(self, p):
        if p.bankrupt:
            return
        self.current_turn = p.id
        self.doubles_streak = 0
        self.last_dice = 0
        self.record_exposure(p)
        if p.jailed:
            if self.controlled(p):
                actions = [Action("jail_roll")]
                if self.liquidation_value(p) >= JAIL_FINE: actions.append(Action("jail_pay",cash=JAIL_FINE))
                actions += [Action("jail_card_"+c) for c in sorted(p.jail_cards)]
                a = self.choose(p,DecisionContext("jail",amount=JAIL_FINE),actions)
                choice = a.kind.removeprefix("jail_")
                if choice.startswith("card_"):
                    kind = choice.removeprefix("card_"); p.jail_cards.remove(kind)
                    self.return_jail_card(kind); p.jailed = False
            else:
                choice = p.strategy.jail_action(self,p)
            if choice == "card" and p.jail_cards:
                self.return_jail_card(p.jail_cards.pop())
                p.jailed = False
            elif choice == "pay":
                self.charge(p,JAIL_FINE,reason="voluntary jail fine")
                if p.bankrupt: return
                p.jailed = False
            if not p.jailed:
                p.jail_attempts = 0  # voluntary release: normal roll, doubles allowed
            else:
                dice_sum, is_double = self.roll()
                self.last_dice = dice_sum
                p.jail_attempts += 1
                if not is_double and p.jail_attempts < 3:
                    self.record_step(p)
                    self.invest(p)
                    return
                p.jailed = False
                p.jail_attempts = 0
                if not is_double:
                    self.charge(p,JAIL_FINE,reason="mandatory jail fine")
                if p.bankrupt: return
                self.move_steps(p,dice_sum)
                self.land(p,dice_sum)
                self.record_step(p)
                self.invest(p)
                return  # doubles used to escape do not earn an extra roll

        doubles_streak = 0
        while not p.bankrupt:
            dice_sum, is_double = self.roll()
            doubles_streak = doubles_streak + 1 if is_double else 0
            self.doubles_streak = doubles_streak
            self.last_dice = dice_sum
            self.log(f"{p.name} rolls {dice_sum} "
                     f"({'doubles' if is_double else 'normal'}).")
            if doubles_streak == 3:
                self.send_to_jail(p)
                self.record_step(p)
                break
            self.move_steps(p, dice_sum)
            self.land(p, dice_sum)
            self.record_step(p)
            if p.bankrupt or p.jailed or not is_double:
                break
        self.invest(p)

    def run(self, max_rounds=None):
        max_rounds = MAX_ROUNDS if max_rounds is None else max_rounds
        self.log(f"GAME START: {len(self.players)} players, seed={self.seed}.")
        while len(self.active()) > 1 and self.round < max_rounds:
            self.round += 1
            for p in self.players:
                if not p.bankrupt:
                    self.take_turn(p)
                if CHECK_INVARIANTS: self.assert_invariants()
                if len(self.active()) <= 1:
                    break
            if (TRADING_ON and len(self.active()) > 1 and TRADE_EVERY_N_ROUNDS
                    and self.round % TRADE_EVERY_N_ROUNDS == 0):
                self.current_turn = 0
                self.doubles_streak = self.last_dice = 0
                self.trade()
                if CHECK_INVARIANTS: self.assert_invariants()

        survivors = self.active()
        finished = len(survivors) == 1
        standings = sorted(self.players, key=self.net_worth, reverse=True)
        self.log("=" * 60)
        self.log("GAME FINISHED BY BANKRUPTCY" if finished else "ROUND LIMIT REACHED (NO OFFICIAL WINNER)")
        self.log(f"Rounds played: {self.round}")
        if finished:
            self.log(f"WINNER: {survivors[0].name}")
        elif survivors:
            leader = max(survivors, key=self.net_worth)
            self.log(f"Net-worth leader at cutoff: {leader.name}")
        self.log("Final standings (book equity = cash + deed prices + building costs - mortgage principal):")
        for p in standings:
            houses = sum(self.board[i].buildings for i in p.properties
                         if self.board[i].kind == "street" and self.board[i].buildings < 5)
            hotels = sum(self.board[i].buildings == 5 for i in p.properties
                         if self.board[i].kind == "street")
            self.log(f"  {p.name}: {'BANKRUPT' if p.bankrupt else 'ACTIVE':8} "
                     f"cash=${p.cash:>5}  net worth=${self.net_worth(p):>5}  "
                     f"deeds={len(p.properties):>2} houses={houses:>2} hotels={hotels}")
        if self.save_log:
            path = output_dir() / LOG_FILE
            path.write_text("\n".join(self.log_lines) + "\n", encoding="utf-8")
            print(f"\nFull game log saved to: {path}")
        return survivors[0] if finished else None


# MULTIPLE-GAME SIMULATION AND AGGREGATED RESULTS

def output_dir() -> Path:
    path = project_root() / OUTPUT_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def seating_for(replicate, lineup):
    """Rotate the lineup so each strategy sits in each seat equally often."""
    if not ROTATE_TURN_ORDER:
        return list(lineup)
    k = (replicate - 1) % len(lineup)
    return list(lineup[k:]) + list(lineup[:k])


def write_csv(name, header, rows):
    path = output_dir() / name
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def experiment_seed(block):
    return RANDOM_SEED + block * SEED_BLOCK


def run_replicates(lineup=None, n_games=None, seed0=None,
                   save_csv=None, label="", allow_log=True):
    """Simulate independent games between strategies and summarize outcomes."""
    n_games = NUM_REPLICATES if n_games is None else n_games
    seed0 = RANDOM_SEED if seed0 is None else seed0
    save_csv = SAVE_RESULTS_CSV if save_csv is None else save_csv
    lineup = list(lineup or STRATEGY_LINEUP)
    if not 1 <= n_games <= SEED_BLOCK:
        raise ValueError("Game count must be positive and no greater than SEED_BLOCK.")
    if allow_log and (SAVE_LOG or PRINT_EVENTS) and not 1 <= LOG_REPLICATE <= n_games:
        raise ValueError("LOG_REPLICATE must be between 1 and NUM_REPLICATES.")

    wins = {name: 0 for name in lineup}
    first_seat_wins = 0
    results = []
    landings = [0] * 41
    rent_owed = [0] * 40
    rent_collected = [0] * 40
    rent_landings = [0] * 40
    exposure_turns = [0] * 40
    exposure_value = [0] * 40
    rounds_all = []
    rounds_completed = []
    board = make_board()

    print(f"Simulating {n_games:,} games: {', '.join(lineup)} {label}".rstrip(), flush=True)
    for replicate in range(1, n_games + 1):
        seed = seed0 + replicate - 1
        seats = seating_for(replicate, lineup)
        selected = replicate == LOG_REPLICATE
        game = MonopolyGame(strategies=seats, seed=seed,
                            save_log=allow_log and SAVE_LOG and selected,
                            print_events=allow_log and PRINT_EVENTS and selected)
        winner = game.run(max_rounds=MAX_ROUNDS)
        completed = winner is not None
        win_name = winner.strategy.name if completed else ""
        if completed:
            wins[win_name] += 1
            first_seat_wins += winner.id == 1
            rounds_completed.append(game.round)
        rounds_all.append(game.round)
        for i in range(41):
            landings[i] += game.landings[i]
        for i in range(40):
            rent_owed[i] += game.rent_owed[i]
            rent_collected[i] += game.rent_collected[i]
            rent_landings[i] += game.rent_landings[i]
            exposure_turns[i] += game.exposure_turns[i]
            exposure_value[i] += game.exposure_value[i]
        results.append({
            "replicate": replicate, "seed": seed, "seating": " | ".join(seats),
            "completed": completed, "winner_strategy": win_name,
            "winner_seat": winner.id if completed else "",
            "winner_net_worth": game.net_worth(winner) if completed else "",
            "rounds": game.round, "survivors_at_end": len(game.active()),
        })
        if SHOW_PROGRESS_EVERY > 0 and (replicate % SHOW_PROGRESS_EVERY == 0
                                        or replicate == n_games):
            print(f"  Completed {replicate:,}/{n_games:,} games", flush=True)

    completed_games = len(rounds_completed)
    avg_len = sum(rounds_all) / n_games
    avg_completed = sum(rounds_completed) / completed_games if completed_games else None

    print("\n" + "=" * 58)
    print("MONOPOLY MONTE CARLO RESULTS " + label)
    print("=" * 58)
    print(f"Games:                         {n_games:,}")
    print(f"Auctions / trading:            {'on' if AUCTIONS_ON else 'off'} / "
          f"{'on' if TRADING_ON else 'off'}")
    print(f"Completed by bankruptcy:       {completed_games:,} ({completed_games / n_games:.2%})")
    print("\nWin percentage by strategy (denominator: ALL games, +/- 95% margin):")
    strategy_rows = []
    for name, count in wins.items():
        pct = count / n_games
        margin = 1.96 * (pct * (1 - pct) / n_games) ** 0.5
        print(f"  {name:<16} {count:>6,} wins  ({pct:>6.2%} +/- {margin:.2%})")
        strategy_rows.append((name, n_games, count, round(100 * pct, 3), round(100 * margin, 3)))
    print(f"\nGames won by the player who moved first: {first_seat_wins / max(completed_games, 1):.2%}")
    print(f"Average game length:           {avg_len:,.2f} rounds (all games)")
    if avg_completed is not None:
        print(f"Average completed game length: {avg_completed:,.2f} rounds")

    if save_csv:
        tag = f"_{label.strip('()').replace(' ', '_').lower()}" if label else ""
        write_csv(REPLICATES_FILE.replace(".csv", f"{tag}.csv"), list(results[0]),
                  [list(r.values()) for r in results])
        write_csv(STRATEGY_FILE.replace(".csv", f"{tag}.csv"),
                  ("strategy", "games", "wins", "win_pct", "margin_95_pct"), strategy_rows)
        summary = [
            ("games", n_games), ("completed_games", completed_games),
            ("unresolved_games", n_games - completed_games),
            ("average_game_length_rounds", round(avg_len, 3)),
            ("average_completed_game_length_rounds", round(avg_completed, 3) if avg_completed else ""),
            ("first_seat_win_pct", round(100 * first_seat_wins / max(completed_games, 1), 3)),
            ("auctions_on", AUCTIONS_ON), ("trading_on", TRADING_ON),
            ("diehard_colors", "+".join(DIEHARD_COLORS)),
            ("first_seed", seed0), ("last_seed", seed0+n_games-1),
        ]
        write_csv(SUMMARY_FILE.replace(".csv", f"{tag}.csv"), ("metric", "value"), summary)
        if not label:
            total = sum(landings)
            names = [sp.name for sp in board] + ["In Jail"]
            names[10] = "Just Visiting"
            write_csv(LANDING_FILE, ("index", "square", "count", "frequency"),
                      [(i, names[i], landings[i], landings[i] / total) for i in range(41)])
            write_csv(RENT_FILE,
                      ("index", "property", "kind", "group", "rent_landings", "rent_owed",
                       "exposure_turns", "exposure_value", "rent_collected"),
                      [(i, board[i].name, board[i].kind, board[i].group, rent_landings[i],
                        rent_owed[i], exposure_turns[i], exposure_value[i], rent_collected[i])
                       for i in range(40) if board[i].kind in ("street", "railroad", "utility")])
        print(f"\nCSV results saved to: {output_dir()}")

    return {"wins": wins, "n_games": n_games, "avg_len": avg_len, "results": results}


def movement_batch(n_steps, seed):
    """Independent full-engine movement run, with exact recorded step count.
    No purchases, no bankruptcy, maximum jail stay. Decks cycle without replacement.
    A final turn may finish after the recording limit; extra steps are not counted.
    """
    if n_steps < 1:
        raise ValueError("Movement batch must contain at least one step")
    game = MonopolyGame(strategies=["Never Buy", "Never Buy"], seed=seed)
    p = game.players[0]
    p.cash = game.players[1].cash = 10 ** 12
    count = 0
    def record(player):
        nonlocal count
        if count < n_steps:
            game.landings[IN_JAIL_INDEX if player.jailed else player.position] += 1
            count += 1
    game.record_step = record
    while count < n_steps:
        game.take_turn(p)
    return np.array(game.landings, dtype=np.int64)


def simulate_movement(n_rolls=None, seed=None, n_batches=None):
    """Equal independent batches; uncertainty is estimated across batches."""
    n_rolls = MOVEMENT_ROLLS if n_rolls is None else n_rolls
    n_batches = MOVEMENT_BATCHES if n_batches is None else n_batches
    seed = experiment_seed(MOVEMENT_SEED_BLOCK) if seed is None else seed
    if not 2 <= n_batches <= SEED_BLOCK or n_rolls < n_batches or n_rolls % n_batches:
        raise ValueError("Use at least two batches and a total divisible by batch count")
    names = [sp.name for sp in make_board()] + ["In Jail"]
    names[10] = "Just Visiting"
    steps = n_rolls // n_batches
    counts = []
    rows = []
    for batch in range(n_batches):
        c = movement_batch(steps, seed + batch)
        counts.append(c)
        rows.extend((batch+1, seed+batch, steps, i, names[i], int(c[i]), c[i]/steps)
                    for i in range(41))
        print(f"Movement batch {batch+1}/{n_batches}: {steps:,} steps", flush=True)
    total = np.sum(counts, axis=0)
    write_csv(MOVEMENT_BATCH_FILE, ("batch", "seed", "steps", "index", "square", "count", "frequency"), rows)
    path = write_csv(MOVEMENT_FILE, ("index", "square", "count", "frequency"),
                     [(i, names[i], int(total[i]), total[i]/n_rolls) for i in range(41)])
    print(f"Movement-only check: {n_rolls:,} steps saved to {path}")
    return total.tolist()


# 7. MARKOV CHAIN AND FINANCIAL ANALYSIS
BOARD = make_board()
RAILROADS = (5, 15, 25, 35)
UTILITIES = (12, 28)
JAIL_SQUARE = 10
N_SQUARE_STATES = 40 * 3
J0, J1, J2 = 120, 121, 122
N_STATES = 123


def state_name(k: int) -> str:
    if k >= 120:
        return f"In Jail ({k - 120} failed tries)"
    sq, d = divmod(k, 3)
    name = "Just Visiting" if sq == JAIL_SQUARE else BOARD[sq].name
    return f"{name} (doubles={d})"


# ---------- where a landing finally ends up (cards, Go To Jail) ----------

def resolve(square: int):
    """Return a list of (final, prob, tag). final is a square 0..39 or 'J'.
    tag: 'roll' (landed by dice), 'card' (moved by a card, normal rent),
         'rail2' (nearest-railroad card: double rent), 'util10' (nearest-utility card)."""
    kind = BOARD[square].kind
    if kind == "go_to_jail":
        return [("J", 1.0, None)]
    if kind not in ("chance", "chest"):
        return [(square, 1.0, "roll")]

    outcomes = []
    deck = CHANCE_CARDS if kind == "chance" else CHEST_CARDS
    q = 1.0 / len(deck)
    fixed = {"go": 0, "illinois": 24, "st_charles": 11, "reading": 5, "boardwalk": 39}
    for card in deck:
        if card == "jail":
            outcomes.append(("J", q, None))
        elif card in fixed:
            outcomes.append((fixed[card], q, "card"))
        elif card == "nearest_rail":
            dest = next((i for i in RAILROADS if i > square), RAILROADS[0])
            outcomes.append((dest, q, "rail2"))
        elif card == "nearest_utility":
            dest = next((i for i in UTILITIES if i > square), UTILITIES[0])
            outcomes.append((dest, q, "util10"))
        elif card == "back_three":
            for final, q2, tag in resolve((square - 3) % 40):
                outcomes.append((final, q * q2, "card" if tag == "roll" else tag))
        else:                                   # money cards: stay on the card square
            outcomes.append((square, q, "card"))
    return outcomes


RESOLVE = {sq: resolve(sq) for sq in range(40)}


# ---------- build P and the rent bookkeeping ----------

def build_chain():
    """P[i, j]: one-step transition matrix on all 123 states.
    Also returns, for each state i, the expected rent-relevant landings of the next roll:
      norm[i, j]      prob. of landing on property j and paying normal rent
      rail2[i, j]     prob. of arriving at railroad j by the 'nearest railroad' card (2x rent)
      util10[i, j]    prob. of arriving at utility j by the 'nearest utility' card (10 x roll)
      util_dice[i, j] sum of prob. x dice total for dice landings on utility j (4x or 10x dice)"""
    P = np.zeros((N_STATES, N_STATES))
    norm = np.zeros((N_STATES, 40))
    rail2 = np.zeros((N_STATES, 40))
    util10 = np.zeros((N_STATES, 40))
    util_dice = np.zeros((N_STATES, 40))

    def land(i, start, roll, prob, next_d):
        """Move from start by roll, resolve cards, and add the transitions from state i."""
        dest = (start + roll) % 40
        for final, q, tag in RESOLVE[dest]:
            w = prob * q
            if final == "J":
                P[i, J0] += w
                continue
            P[i, final * 3 + next_d] += w
            if BOARD[final].kind in ("street", "railroad", "utility"):
                if tag == "rail2":
                    rail2[i, final] += w
                elif tag == "util10":
                    util10[i, final] += w
                else:
                    norm[i, final] += w
                    if tag == "roll" and BOARD[final].kind == "utility":
                        util_dice[i, final] += w * roll

    for a in range(1, 7):
        for b in range(1, 7):
            p, r, dbl = 1 / 36, a + b, a == b
            # Ordinary states (square, d)
            for sq in range(40):
                for d in range(3):
                    i = sq * 3 + d
                    if dbl and d == 2:
                        P[i, J0] += p            # third double in a row: straight to jail
                    else:
                        land(i, sq, r, p, d + 1 if dbl else 0)
            # Jail states
            for k, i in enumerate((J0, J1, J2)):
                if dbl or k == 2:                # doubles, or 3rd failure (pay $50): leave
                    land(i, JAIL_SQUARE, r, p, 0)
                else:
                    P[i, (J1, J2)[k]] += p       # stay in jail
    assert np.allclose(P.sum(axis=1), 1.0)
    return P, norm, rail2, util10, util_dice


# ---------- regularity (Def. 9.2.1) ----------

def reachable_from(P, start):
    seen, stack = {start}, [start]
    while stack:
        i = stack.pop()
        for j in np.nonzero(P[i] > 0)[0]:
            if j not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return sorted(seen)


def smallest_positive_power(P, max_k=500):
    """Smallest k with every entry of P^k > 0 (regular chain), or None."""
    A = (P > 0).astype(float)
    M = A.copy()
    for k in range(1, max_k + 1):
        if (M > 0).all():
            return k
        M = ((M @ A) > 0).astype(float)
    return None


def stationary(P):
    """Solve pi = pi P with sum(pi) = 1 (Theorem 9.3.1)."""
    n = P.shape[0]
    A = P.T - np.eye(n)
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return np.linalg.solve(A, b)


# ---------- main analysis ----------

def read_average_game_length():
    path = output_dir() / "monopoly_summary_results.csv"
    if not path.exists():
        return None
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["metric"] == "average_completed_game_length_rounds" and row["value"]:
                return float(row["value"])
    return None


def analyze_markov_chain():
    P_full, norm_f, rail2_f, util10_f, dice_f = build_chain()

    # 1. Remove unreachable states (e.g. nobody ever ends a roll on Go To Jail)
    keep = reachable_from(P_full, 0)                 # start: on GO, no doubles
    removed = [k for k in range(N_STATES) if k not in keep]
    P = P_full[np.ix_(keep, keep)]
    assert np.allclose(P.sum(axis=1), 1.0)

    # 2. Regularity check: some power of P strictly positive
    k_reg = smallest_positive_power(P)

    # 3. Stationary distribution
    pi_kept = stationary(P)
    pi = np.zeros(N_STATES)
    pi[keep] = pi_kept
    assert np.allclose(pi @ P_full, pi, atol=1e-12)

    # Per-square landing probability (per roll); index 40 = In Jail
    square_pi = np.zeros(41)
    for k in range(N_SQUARE_STATES):
        square_pi[k // 3] += pi[k]
    square_pi[40] = pi[J0] + pi[J1] + pi[J2]

    # Rolls per turn: a roll starts a new turn from (square, 0) or any jail state
    start_states = [k for k in range(N_SQUARE_STATES) if k % 3 == 0] + [J0, J1, J2]
    f_start = pi[start_states].sum()
    rolls_per_turn = 1 / f_start

    # Expected rent-relevant landings per opponent TURN for each property
    per_turn = lambda W: (pi @ W) / f_start
    norm_rate, rail2_rate = per_turn(norm_f), per_turn(rail2_f)
    util10_rate, dice_rate = per_turn(util10_f), per_turn(dice_f)

    # Convergence from the start of the game (how fast P^n approaches pi)
    x = np.zeros(N_STATES)
    x[0] = 1.0
    conv_rows, steps_to_tol = [], None
    for step in range(1, 401):
        x = x @ P_full
        tv = 0.5 * np.abs(x - pi).sum()
        if step in (1, 2, 5, 10, 20, 30, 50, 75, 100):
            conv_rows.append((step, round(step / rolls_per_turn, 1), tv))
        if steps_to_tol is None and tv < TV_TOLERANCE:
            steps_to_tol = step

    # ---------------- outputs ----------------
    names = [sp.name for sp in BOARD] + ["In Jail"]
    names[JAIL_SQUARE] = "Just Visiting"
    order = np.argsort(-square_pi)
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    write_csv("landing_probabilities.csv",
              ("index", "square", "kind", "group", "pi_per_roll", "landings_per_turn",
               "vs_uniform_1_40", "rank"),
              [(i, names[i], BOARD[i].kind if i < 40 else "jail",
                BOARD[i].group if i < 40 else "", square_pi[i], square_pi[i] / f_start,
                square_pi[i] * 40, rank[i]) for i in range(41)])
    write_csv("markov_states.csv", ("state", "description", "pi", "reachable"),
              [(k, state_name(k), pi[k], k in keep) for k in range(N_STATES)])

    # 14.3: income per opponent turn and per round, for every property and level
    def street_income(j, rent):
        return norm_rate[j] * rent

    def rail_income(j, rent):
        return (norm_rate[j] + 2 * rail2_rate[j]) * rent

    def util_income(j, multiplier):
        return multiplier * dice_rate[j] + 70 * util10_rate[j]   # card: 10 x new roll (avg 7)

    prop_rows = []
    for j, s in enumerate(BOARD):
        if s.kind == "street":
            levels = [("alone (base rent)", s.rents[0], 0),
                      ("full set, no houses", 2 * s.rents[0], 0),
                      ("1 house", s.rents[1], 1), ("2 houses", s.rents[2], 2),
                      ("3 houses", s.rents[3], 3), ("4 houses", s.rents[4], 4),
                      ("hotel", s.rents[5], 5)]
            for label, rent, builds in levels:
                inv = s.price + builds * s.build_cost
                prop_rows.append((j, s.name, s.group, label, rent, inv, street_income(j, rent)))
        elif s.kind == "railroad":
            for n in range(1, 5):
                rent = 25 * 2 ** (n - 1)
                prop_rows.append((j, s.name, "Railroads", f"{n} railroad(s) owned", rent,
                                  s.price, rail_income(j, rent)))
        elif s.kind == "utility":
            for mult, label in ((4, "1 utility owned"), (10, "both utilities owned")):
                prop_rows.append((j, s.name, "Utilities", label, f"{mult} x dice",
                                  s.price, util_income(j, mult)))

    def finish(row):
        j, name, group, label, rent, inv, inc_turn = row
        inc_round = inc_turn * N_OPPONENTS
        return (j, name, group, label, rent, inv, round(inc_turn, 4), round(inc_round, 4),
                round(100 * inc_round / inv, 4), round(inv / inc_round, 1) if inc_round else "")

    write_csv("income_14_3_properties.csv",
              ("index", "property", "group", "level", "rent", "investment",
               "income_per_opponent_turn", "income_per_round", "return_pct_per_round",
               "payback_rounds"),
              [finish(r) for r in prop_rows])

    # Color groups (and railroads / utilities as groups)
    groups = {}
    for j, s in enumerate(BOARD):
        if s.kind == "street":
            groups.setdefault(s.group, []).append(j)
    group_rows = []
    for g, idx in groups.items():
        for label, builds in (("full set, no houses", 0), ("1 house each", 1),
                              ("2 houses each", 2), ("3 houses each", 3),
                              ("4 houses each", 4), ("hotel each", 5)):
            inv = sum(BOARD[j].price + builds * BOARD[j].build_cost for j in idx)
            inc = sum(street_income(j, BOARD[j].rents[builds] if builds else 2 * BOARD[j].rents[0])
                      for j in idx)
            group_rows.append((g, label, len(idx), inv, inc))
    group_rows.append(("Railroads", "all 4 owned", 4, 800,
                       sum(rail_income(j, 200) for j in RAILROADS)))
    group_rows.append(("Utilities", "both owned", 2, 300,
                       sum(util_income(j, 10) for j in UTILITIES)))

    avg_len = read_average_game_length()
    out_groups = []
    for g, label, n, inv, inc in group_rows:
        inc_round = inc * N_OPPONENTS
        payback = inv / inc_round
        out_groups.append((g, label, n, inv, round(inc, 4), round(inc_round, 4),
                           round(100 * inc_round / inv, 4), round(payback, 1),
                           "" if avg_len is None else ("yes" if payback < avg_len else "no")))
    write_csv("income_14_3_groups.csv",
              ("group", "level", "n_properties", "investment", "income_per_opponent_turn",
               "income_per_round", "return_pct_per_round", "payback_rounds_14_4",
               "pays_off_within_avg_game"),
              out_groups)

    # 14.4: value of buying with n rounds left (pi-based): V(n) = n * income_per_round - investment
    horizon = list(range(0, 201, 5))
    v_rows = []
    for g, label, n, inv, inc in group_rows:
        inc_round = inc * N_OPPONENTS
        for h in horizon:
            v_rows.append((g, label, h, round(h * inc_round - inv, 2)))
    write_csv("value_of_buying_14_4.csv", ("group", "level", "rounds_left", "value"), v_rows)

    # Summary
    jail_pi = square_pi[40] + square_pi[JAIL_SQUARE]
    lines = [
        "MARKOV CHAIN SUMMARY",
        "Analytical policy: maximum jail stay; independent draws from full decks.",
        "Full-game fixed bots use an early/late jail policy and cycling decks.",
        f"States defined: {N_STATES}  (40 squares x 3 doubles counts + 3 jail states)",
        f"Unreachable states removed: {len(removed)}",
        *[f"   - {state_name(k)}" for k in removed],
        f"States kept: {len(keep)}",
        f"Regular (Def. 9.2.1): {'YES' if k_reg else 'NO'}"
        + (f" - every entry of P^{k_reg} is > 0" if k_reg else ""),
        f"Average rolls per turn: {rolls_per_turn:.4f}",
        f"Rolls until within {TV_TOLERANCE} (total variation) of pi, starting on GO: "
        f"{steps_to_tol} (about {steps_to_tol / rolls_per_turn:.1f} turns)",
        "",
        "Convergence from GO (step, turns, total variation distance to pi):",
        *[f"   {s:>4} rolls  {t:>5} turns  {tv:.4f}" for s, t, tv in conv_rows],
        "",
        "Top 10 squares (probability per roll; uniform would be 0.0250):",
        *[f"   {r + 1:>2}. {names[i]:<24} {square_pi[i]:.5f}" for r, i in enumerate(order[:10])],
        f"In Jail + Just Visiting combined: {jail_pi:.5f}",
        f"Average game length used for 14.4 comparison: {avg_len}",
    ]
    (output_dir() / "markov_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return {"pi": pi, "square_pi": square_pi, "f_start": f_start, "keep": keep,
            "norm_rate": norm_rate, "rail2_rate": rail2_rate, "util10_rate": util10_rate,
            "dice_rate": dice_rate}




# 8. DIEHARD COLOR SWEEP
def run_diehard_sweep():
    global DIEHARD_COLORS
    original_colors = DIEHARD_COLORS
    try:
        rows = []
        for color in COLORS:
            DIEHARD_COLORS = (color,)
            out = run_replicates(lineup=FOCAL, n_games=GAMES_PER_COLOR, seed0=experiment_seed(DIEHARD_SEED_BLOCK), save_csv=False, allow_log=False, label=f"(Diehard={color})")
            n = out["n_games"]
            for name, wins in out["wins"].items():
                pct = wins / n
                rows.append((color, name, n, wins, round(100 * pct, 3),
                             round(100 * 1.96 * (pct * (1 - pct) / n) ** 0.5, 3), round(out["avg_len"], 2), experiment_seed(DIEHARD_SEED_BLOCK)))

        with (output_dir() / "diehard_sweep.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("diehard_color", "strategy", "games", "wins", "win_pct", "margin_95_pct",
                        "avg_game_length_all_games", "first_seed"))
            w.writerows(rows)
        print("Saved diehard_sweep.csv")

    finally:
        DIEHARD_COLORS = original_colors
    # Stable tie-break: first in COLORS, with tied results explicitly reported.
    focal = [r for r in rows if r[1] == "Diehard"]
    best_wins = max(r[3] for r in focal)
    tied = [r[0] for r in focal if r[3] == best_wins]
    write_csv("diehard_selection.csv", ("selected_color", "tied_colors", "wins", "games", "first_seed", "applied_to_evaluation"),
              [(tied[0], "+".join(tied), best_wins, GAMES_PER_COLOR, experiment_seed(DIEHARD_SEED_BLOCK), AUTO_SELECT_DIEHARD_COLOR)])
    if len(tied)>1: print("Diehard selection tie (first color wins):", ", ".join(tied))
    return tied[0]


# 9. MODEL VALIDATION AND FIGURES
# Chart styling (validated categorical palette, light mode)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "legend.frameon": False, "savefig.dpi": 200,
})


def read(name):
    with (output_dir() / name).open() as f:
        return list(csv.DictReader(f))


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def t95(df):
    """Two-sided 95% Student t quantile (rounded table; conservative above 30 df)."""
    table = [12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228,
             2.201,2.179,2.160,2.145,2.131,2.120,2.110,2.101,2.093,2.086,
             2.080,2.074,2.069,2.064,2.060,2.056,2.052,2.048,2.045,2.042]
    if df<1: raise ValueError("At least two batches required")
    return table[min(df,30)-1]


def read_movement_batches(total_steps, pooled):
    groups = {}
    for r in read(MOVEMENT_BATCH_FILE):
        groups.setdefault(int(r["batch"]),[]).append(r)
    ids = sorted(groups)
    values = []
    seeds = set()
    if len(ids)<2: raise ValueError("Need at least two independent movement batches")
    for bid in ids:
        rs = sorted(groups[bid],key=lambda r:int(r["index"]))
        if [int(r["index"]) for r in rs] != list(range(41)):
            raise ValueError("Movement batch must have exactly 41 indexed rows")
        steps = int(rs[0]["steps"])
        seed = int(rs[0]["seed"])
        if seed in seeds or steps*len(ids)!=total_steps or any(int(r["seed"])!=seed or int(r["steps"])!=steps for r in rs):
            raise ValueError("Inconsistent movement batch sizes or seeds")
        seeds.add(seed)
        counts = np.array([int(r["count"]) for r in rs])
        if np.any(counts<0) or counts.sum()!=steps: raise ValueError("Invalid batch counts")
        values.append(counts/steps)
    values=np.array(values)
    if not np.allclose(values.mean(axis=0),pooled): raise ValueError("Batch and pooled files disagree")
    return ids, values


# Published reference constants; never used to calibrate/train a policy.
# Ash & Bishop (1972), Monopoly as a Markov Process, Table I (p=0),
# PDF p.9: expected position occurrences per turn, NOT probabilities per roll.
# Their index 30 denotes incarceration, not the physical Go To Jail square.
ASH_BISHOP_LANDINGS = (
    .0345904,.0238252,.0210683,.0241763,.0260343,.0332449,.0253014,.0096756,
    .0259620,.0257326,.0253909,.0303370,.0310260,.0258042,.0287890,.0312800,
    .0318117,.0272474,.0334833,.0333734,.0335340,.0310290,.0124010,.0304690,
    .0355326,.0343378,.0301120,.0298999,.0314613,.0289685,.1122458,.0299534,
    .0293420,.0264392,.0279291,.0271871,.0096825,.0244447,.0243572,.0294734)
# Table III, p=0, PDF p.14: dollars per opponent turn, hotels on all streets,
# one owner of all four railroads / both utilities.
ASH_BISHOP_RENT = {"Brown":16.84,"Light Blue":43.65,"Pink":68.02,"Orange":95.40,
    "Red":103.65,"Yellow":103.74,"Green":114.70,"Dark Blue":95.62,
    "Railroads":27.33,"Utilities":4.37}
# Stewart (1996), Monopoly Revisited, Scientific American, October, p.118.
# Reported occupancy percentages converted to fractions; observation convention
# and jail treatment differ/are not fully specified, so not used as a numeric test.
STEWART_OCCUPANCY = {"Jail":.0589,"Illinois Avenue":.0318,"GO":.0311,
    "B. & O. Railroad":.0306,"Reading Railroad":.0299,"Pennsylvania Railroad":.0291,
    "Short Line":.0244,"Water Works":.0281,"Electric Company":.0262,
    "Chance (36)":.0087,"Go To Jail":0.0}


def compare_literature(chain):
    """Descriptive published-vs-current comparisons, not additional simulations."""
    rates = chain["square_pi"]/chain["f_start"]
    rows=[]
    for paper_i, published in enumerate(ASH_BISHOP_LANDINGS):
        i = IN_JAIL_INDEX if paper_i==30 else paper_i
        name = "In Jail" if i==40 else "Just Visiting" if i==10 else BOARD[i].name
        model = rates[i]
        rows.append((paper_i,i,name,published,model,model-published,100*(model/published-1)))
    write_csv("literature_landing_comparison.csv",
              ("paper_index","model_index","square","ash_bishop_per_turn","model_per_turn","difference_per_turn","relative_difference_pct"),rows)
    groups=read("income_14_3_groups.csv")
    income=[]
    for group,published in ASH_BISHOP_RENT.items():
        level = "all 4 owned" if group=="Railroads" else "both owned" if group=="Utilities" else "hotel each"
        model=float(next(r["income_per_opponent_turn"] for r in groups if r["group"]==group and r["level"]==level))
        income.append((group,level,published,model,model-published,100*(model/published-1)))
    write_csv("literature_rent_comparison.csv",("group","level","ash_bishop_dollars_per_opponent_turn","model_dollars_per_opponent_turn","difference_dollars","relative_difference_pct"),income)
    write_csv("literature_stewart_reference.csv",("location","published_occupancy_probability","source","note"),
              [(name,v,"Stewart 1996 p.118","Occupancy convention/jail policy not matched; descriptive reference only") for name,v in STEWART_OCCUPANCY.items()])
    # Fixed reference for later interpretation (not a target or training feature).
    write_csv("literature_strategy_reference.csv",("rank","property_group","source"),
              [(i+1,g,"Eithun, Lamb & Young (2017), p.53; two-player static hill-climb strategy")
               for i,g in enumerate(("Railroads","Orange","Light Blue","Brown","Pink","Utilities","Dark Blue","Red","Yellow","Green"))])
    if SAVE_GRAPHS:
        fig,ax=plt.subplots(figsize=(9,10))
        order=sorted(rows,key=lambda r:r[3]); y=np.arange(len(order))
        labels=[f"{r[1]:02d} {r[2]}" for r in order]
        ax.barh(y-.18,[100*r[3] for r in order],.36,color=BLUE,label="Ash & Bishop (1972), p=0")
        ax.barh(y+.18,[100*r[4] for r in order],.36,color=ORANGE,label="Our Markov model")
        ax.set_yticks(y,labels,fontsize=8); ax.set_xlabel("Expected occurrences per turn × 100 (not per-roll probability)")
        ax.set_title("Published position frequencies vs. our model"); ax.legend(fontsize=8); grid(ax)
        fig.tight_layout(); fig.savefig(figures_dir()/"literature_landing_comparison.png"); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5.5)); y=np.arange(len(income))
        ax.barh(y-.18,[r[2] for r in income],.36,color=BLUE,label="Ash & Bishop (1972), Table III")
        ax.barh(y+.18,[r[3] for r in income],.36,color=ORANGE,label="Our Markov model")
        ax.set_yticks(y,[r[0] for r in income]); ax.set_xlabel("Expected rent ($ per opponent turn)")
        ax.set_title("Published rental income vs. our model (p=0)"); ax.legend(fontsize=8); grid(ax)
        fig.tight_layout(); fig.savefig(figures_dir()/"literature_rent_comparison.png"); plt.close(fig)
    print("Literature comparison: descriptive only; differences in rules and conventions are not fitted away.")
    print(f"  Mean absolute position frequency difference: {100*np.mean([abs(r[5]) for r in rows]):.4f} percentage points per turn")
    print(f"  Mean absolute relative rental income difference: {np.mean([abs(r[5]) for r in income]):.2f}%")


def compare_results(chain=None):
    if chain is None:
        chain = analyze_markov_chain()
    sq_pi = chain["square_pi"]
    names = [r["square"] for r in read("landing_probabilities.csv")]

    # ---------------- Check 1: landing frequencies ----------------
    move = np.array([float(r["frequency"]) for r in read("landing_counts_movement_only.csv")])
    move_n = sum(int(r["count"]) for r in read("landing_counts_movement_only.csv"))
    full = np.array([float(r["frequency"]) for r in read("landing_counts_full_games.csv")])
    full_n = sum(int(r["count"]) for r in read("landing_counts_full_games.csv"))
    batch_ids, batch_values = read_movement_batches(move_n, move)
    n_batches = len(batch_ids)
    se = batch_values.std(axis=0, ddof=1) / math.sqrt(n_batches)
    critical = t95(n_batches-1)
    margin = critical * se
    tstat = np.divide(move - sq_pi, se, out=np.full(41,np.nan), where=se>0)
    lo, hi = np.maximum(0,move-margin), np.minimum(1,move+margin)
    rows = [(i, names[i], sq_pi[i], move[i], full[i], move[i]-sq_pi[i], se[i],
             lo[i], hi[i], tstat[i] if np.isfinite(tstat[i]) else "", n_batches)
            for i in range(41)]
    write_csv("check1_landing_comparison.csv",
              ("index", "square", "pi_markov", "sim_movement_only", "sim_full_games",
               "difference_movement", "batch_standard_error", "ci95_low", "ci95_high",
               "t_statistic_movement", "n_batches"), rows)
    batch_seeds = {int(r["batch"]):int(r["seed"]) for r in read(MOVEMENT_BATCH_FILE)}
    write_csv("movement_batch_summary.csv", ("batch", "seed", "steps", "tv_distance_to_chain"),
              [(bid, batch_seeds[bid], move_n//n_batches,
                .5*np.abs(freq-sq_pi).sum()) for bid,freq in zip(batch_ids,batch_values)])

    order = [i for i in np.argsort(sq_pi) if sq_pi[i] > 0]
    fig, ax = plt.subplots(figsize=(8, 10))
    y = np.arange(len(order))
    ax.barh(y, sq_pi[order], color=BLUE, height=0.7, label="Markov chain π (exact)")
    ax.errorbar(move[order], y, xerr=[move[order]-lo[order],hi[order]-move[order]],
                fmt="o", color=ORANGE, markersize=5, capsize=2, zorder=3,
                label=f"Movement only ({n_batches} batches; pointwise 95% CI)")
    ax.scatter(full[order], y, color=AQUA, s=22, zorder=4, marker="D",
               edgecolor="white", linewidth=0.8, label=f"Full games, adaptive jail ({full_n:,} steps)")
    ax.axvline(1 / 40, color=MUTED, linestyle="--", linewidth=1)
    ax.text(1 / 40, len(order) - 0.2, " uniform 1/40", color=MUTED, fontsize=8, va="bottom")
    ax.set_yticks(y, [names[i] for i in order], fontsize=8)
    ax.set_xlabel("Probability of ending a roll on the square")
    ax.set_title("Check 1: Markov chain vs. simulated landing frequencies")
    ax.legend(loc="lower right", fontsize=8)
    grid(ax)
    fig.tight_layout()
    if SAVE_GRAPHS: fig.savefig(figures_dir() / "check1_landing_probabilities.png")
    plt.close(fig)

    # ---------------- Check 2: predicted vs. simulated rent ----------------
    rent = read("rent_check.csv")
    nr, r2, u10, dr = chain["norm_rate"], chain["rail2_rate"], chain["util10_rate"], chain["dice_rate"]
    c2 = []
    for r in rent:
        j, kind = int(r["index"]), r["kind"]
        turns, value = int(r["exposure_turns"]), float(r["exposure_value"])
        if kind == "street":
            pred = nr[j] * value
            pred_land = nr[j] * turns
        elif kind == "railroad":
            pred = (nr[j] + 2 * r2[j]) * value
            pred_land = (nr[j] + r2[j]) * turns
        else:
            pred = dr[j] * value + 70 * u10[j] * turns
            pred_land = (nr[j] + u10[j]) * turns
        sim = float(r["rent_owed"])
        c2.append((j, r["property"], r["group"], int(r["rent_landings"]), round(pred_land, 1),
                   sim, round(pred, 1), round(sim / pred, 4) if pred else ""))
    write_csv("check2_rent_comparison.csv",
              ("index", "property", "group", "sim_rent_landings", "predicted_rent_landings",
               "sim_rent_total", "predicted_rent_total", "sim_over_predicted"), c2)

    sim_tot = np.array([r[5] for r in c2])
    pred_tot = np.array([r[6] for r in c2])
    fig, ax = plt.subplots(figsize=(7, 6))
    lim = max(sim_tot.max(), pred_tot.max(), 1) * 1.05 / 1e6
    ax.plot([0, lim], [0, lim], color=MUTED, linestyle="--", linewidth=1)
    ax.text(lim * 0.62, lim * 0.55, "perfect agreement", color=MUTED, fontsize=8, rotation=38)
    ax.scatter(pred_tot / 1e6, sim_tot / 1e6, color=BLUE, s=48, edgecolor="white", linewidth=1.5, zorder=3)
    for k in np.argsort(-sim_tot)[:4]:
        ax.annotate(c2[k][1], (pred_tot[k] / 1e6, sim_tot[k] / 1e6), xytext=(6, -3),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Rent predicted by 14.3 formula (π × rent), $ millions")
    ax.set_ylabel("Rent charged in simulated games, $ millions")
    ax.set_title("Check 2: predicted vs. simulated rent, all properties")
    grid(ax, "both")
    fig.tight_layout()
    if SAVE_GRAPHS: fig.savefig(figures_dir() / "check2_rent_predicted_vs_simulated.png")
    plt.close(fig)

    # ---------------- 14.3: return per round by color group ----------------
    groups = read("income_14_3_groups.csv")
    three = [g for g in groups if g["level"] in ("3 houses each", "all 4 owned", "both owned")]
    three.sort(key=lambda g: float(g["return_pct_per_round"]))
    fig, ax = plt.subplots(figsize=(7, 4.8))
    vals = [float(g["return_pct_per_round"]) for g in three]
    labels = [g["group"] + ("" if g["group"] in ("Railroads", "Utilities") else " (3 houses)")
              for g in three]
    ax.barh(labels, vals, color=BLUE, height=0.65)
    for i, v in enumerate(vals):
        ax.text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("Rent earned per round as % of total investment (3 opponents)")
    ax.set_title("14.3: Return per round by group")
    grid(ax)
    fig.tight_layout()
    if SAVE_GRAPHS: fig.savefig(figures_dir() / "income_14_3_return_by_group.png")
    plt.close(fig)

    # ---------------- 14.4: payback time vs. game length ----------------
    avg_len = read_average_game_length()
    color_groups = [g["group"] for g in groups if g["level"] == "full set, no houses"]
    def payback(group, level):
        return next(float(g["payback_rounds_14_4"]) for g in groups
                    if g["group"] == group and g["level"] == level)
    p0 = [payback(g, "full set, no houses") for g in color_groups]
    p3 = [payback(g, "3 houses each") for g in color_groups]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(color_groups))
    ax.barh(y + 0.19, p0, height=0.36, color=BLUE, label="Full set, no houses")
    ax.barh(y - 0.19, p3, height=0.36, color=ORANGE, label="3 houses on each")
    for i in range(len(color_groups)):
        ax.text(p0[i] + 1.5, i + 0.19, f"{p0[i]:.0f}", va="center", fontsize=8, color=INK2)
        ax.text(p3[i] + 1.5, i - 0.19, f"{p3[i]:.0f}", va="center", fontsize=8, color=INK2)
    if avg_len:
        ax.axvline(avg_len, color=INK2, linestyle="--", linewidth=1)
        ax.text(avg_len + 1.5, len(color_groups) - 1,
                f"average game length\n({avg_len:.0f} rounds)", fontsize=8, color=INK2)
    ax.set_yticks(y, color_groups)
    ax.invert_yaxis()
    ax.set_xlabel("Rounds of rent needed to pay back the investment (3 opponents)")
    ax.set_title("14.4: Payback time vs. how long games last")
    ax.legend(loc="center right", fontsize=8)
    grid(ax)
    fig.tight_layout()
    if SAVE_GRAPHS: fig.savefig(figures_dir() / "payback_14_4_vs_game_length.png")
    plt.close(fig)

    # ---------------- Diehard color sweep (optional) ----------------
    sweep_path = output_dir() / "diehard_sweep.csv"
    if sweep_path.exists():
        sweep = [r for r in read("diehard_sweep.csv") if r["strategy"] == "Diehard"]
        sweep.sort(key=lambda r: float(r["win_pct"]))
        fig, ax = plt.subplots(figsize=(7, 4.2))
        vals = [float(r["win_pct"]) for r in sweep]
        errs = [float(r["margin_95_pct"]) for r in sweep]
        ax.barh([r["diehard_color"] for r in sweep], vals, xerr=errs, color=BLUE, height=0.6,
                error_kw={"ecolor": INK2, "capsize": 3, "linewidth": 1})
        for i, (v, e) in enumerate(zip(vals, errs)):
            ax.text(v + e + 0.4, i, f"{v:.1f}%", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, max(1, max(v + e for v, e in zip(vals, errs)) * 1.15))
        ax.set_xlabel(f"Diehard win rate, % ({sweep[0]['games']} games per color)")
        ax.set_title("Diehard win rate by chosen color group")
        grid(ax)
        fig.tight_layout()
        if SAVE_GRAPHS: fig.savefig(figures_dir() / "diehard_sweep_win_rates.png")
        plt.close(fig)

    # ---------------- printed summary ----------------
    worst = int(np.argmax(np.abs(move - sq_pi)))
    print("\nCHECK 1 (movement only):")
    print(f"  largest |sim - pi| = {abs(move[worst] - sq_pi[worst]):.5f} on {names[worst]}")
    print(f"  pooled TV distance = {.5*np.abs(move-sq_pi).sum():.6f}")
    print(f"  independent batches = {n_batches}; pointwise Student t intervals, not simultaneous")
    print("  Note: cycling decks vs independent draws; full games additionally have adaptive jail.")
    worst_f = int(np.argmax(np.abs(full - sq_pi)))
    print(f"  full games: largest |sim - pi| = {abs(full[worst_f] - sq_pi[worst_f]):.5f} on {names[worst_f]}")
    ratio = sim_tot.sum() / pred_tot.sum() if pred_tot.sum() else float("nan")
    print(f"CHECK 2: total simulated rent / predicted = {ratio:.4f}")
    print(f"Figures saved to {figures_dir()}")




# 10. STRATEGY EXPERIMENTS
def margin(p, n):
    return 1.96 * (p * (1 - p) / n) ** 0.5

def run_strategy_experiments(baseline=None, redraw_only=False):
    rows = []
    REDRAW_ONLY = redraw_only
    if REDRAW_ONLY:
        with (output_dir() / "experiments_summary.csv").open() as f:
            for r in csv.DictReader(f):
                rows.append((r["experiment"], r["strategy"], int(r["games"]), int(r["wins"]),
                             float(r["win_pct"]), float(r["margin_95_pct"]),
                             r["each_rational_player_win_pct"], r["unfinished_pct"],
                             r["avg_game_length_rounds"]))

    # Experiment 1: all four strategies in the same game
    out = None if REDRAW_ONLY else baseline if baseline is not None else run_replicates(lineup=FOCAL, n_games=GAMES_PER_EXPERIMENT, seed0=experiment_seed(EXPERIMENT1_SEED_BLOCK), save_csv=False, allow_log=False, label="(all four together)")
    for name in ([] if REDRAW_ONLY else FOCAL):
        n = out["n_games"]
        unfinished1 = n - sum(out["wins"].values())
        p = out["wins"][name] / n
        rows.append(("1: all four together", name, n, out["wins"][name], round(100 * p, 3),
                     round(100 * margin(p, n), 3), "", round(100 * unfinished1 / n, 3),
                     round(out["avg_len"], 2)))

    # Experiments 2-5
    for k, focal in enumerate([] if REDRAW_ONLY else FOCAL, start=2):
        out = run_replicates(lineup=[focal, RATIONAL, RATIONAL, RATIONAL], n_games=GAMES_PER_EXPERIMENT, seed0=experiment_seed(FOCAL_SEED_BLOCK+k-2),
                                 save_csv=False, allow_log=False, label=f"({focal} vs 3 Reserve Bots)")
        n = out["n_games"]
        w = out["wins"][focal]
        w_rat = out["wins"][RATIONAL]
        unfinished = n - w - w_rat
        p = w / n
        rows.append((f"{k}: {focal} vs 3 Reserve Bots", focal, n, w, round(100 * p, 3),
                     round(100 * margin(p, n), 3), round(100 * w_rat / n / 3, 3),
                     round(100 * unfinished / n, 3), round(out["avg_len"], 2)))

    with (output_dir() / ("experiments_summary_redraw.csv" if REDRAW_ONLY else "experiments_summary.csv")).open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(("experiment", "strategy", "games", "wins", "win_pct", "margin_95_pct",
                     "each_rational_player_win_pct", "unfinished_pct", "avg_game_length_rounds"))
        wr.writerows(rows)

    if not REDRAW_ONLY:
        e1_seed = baseline["results"][0]["seed"] if baseline is not None else experiment_seed(EXPERIMENT1_SEED_BLOCK)
        seed_rows = [(1,e1_seed,e1_seed+int(rows[0][2])-1,baseline is not None)]
        for k in range(2,6):
            start = experiment_seed(FOCAL_SEED_BLOCK+k-2)
            n = next(r[2] for r in rows if r[0].startswith(f"{k}:"))
            seed_rows.append((k,start,start+n-1,False))
        write_csv("experiment_seeds.csv",("experiment","first_seed","last_seed","reused_baseline"),seed_rows)
    if not SAVE_GRAPHS:
        return rows

    # Chart: experiment 1
    e1 = sorted([r for r in rows if r[0].startswith("1")], key=lambda r: r[4])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK2, "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7, 3.6))
    vals, errs = [r[4] for r in e1], [r[5] for r in e1]
    ax.barh([r[1] for r in e1], vals, xerr=errs, color=BLUE, height=0.6,
            error_kw={"ecolor": INK2, "capsize": 3, "linewidth": 1})
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v + e + 0.8, i, f"{v:.1f}%", va="center", fontsize=8, color=INK2,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(25, color=INK2, linestyle="--", linewidth=1)
    ax.text(25.5, -0.55, "fair share (25%)", fontsize=8, color=INK2)
    ax.set_xlim(0, max(max(v + e for v, e in zip(vals, errs)) * 1.2, 32))
    ax.set_xlabel(f"Share of {e1[0][2]:,} games won")
    ax.set_title("Experiment 1: all four strategies in the same game",
                 fontweight="bold", color="#0b0b0b")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figures_dir() / "experiment1_all_four.png")
    plt.close(fig)

    # Chart: experiments 2-5
    vs = [r for r in rows if not r[0].startswith("1")]
    vs.sort(key=lambda r: r[4])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK2, "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7, 3.6))
    vals, errs = [r[4] for r in vs], [r[5] for r in vs]
    ax.barh([r[1] for r in vs], vals, xerr=errs, color=BLUE, height=0.6,
            error_kw={"ecolor": INK2, "capsize": 3, "linewidth": 1})
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v + e + 0.8, i, f"{v:.1f}%", va="center", fontsize=8, color=INK2,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(25, color=INK2, linestyle="--", linewidth=1)
    ax.text(25.5, -0.55, "fair share (25%)", fontsize=8, color=INK2)
    ax.set_xlim(0, max(max(v + e for v, e in zip(vals, errs)) * 1.2, 32))
    ax.set_xlabel(f"Win rate against 3 Reserve Bots ({vs[0][2]:,} games each)")
    ax.set_title("Experiments 2–5: each strategy vs. 3 Reserve Bots",
                 fontweight="bold", color="#0b0b0b")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figures_dir() / "experiments_vs_rational.png")
    plt.close(fig)
    print("Saved strategy experiment charts")
    return rows


# 11. PHASE 1 + PHASE 2 RULE TESTS (kept inside the single project file)

# =====================================================================
# PHASE 3: STATE, OBSERVATION, LEGAL ACTIONS AND MDP ENVIRONMENT
# =====================================================================
# Formal model: S is the full engine configuration (physical board, decks,
# player policies, time, plus suspended execution/continuation).  At the
# learner's decision epochs, action a is applied and the simulator executes
# compulsory events and fixed opponent policies until the next decision.
# This samples P(s'|s,a) without enumerating the full transition matrix.
# Reward = 1 only on a learner win; 0 otherwise (including finite cutoff).
# The observable projection hides shuffled deck order and policy identities.
# Therefore the full process is an MDP for fixed opponents, whereas a
# feed-forward agent using this observation solves a partially observable
# approximation.  No published ranking or stationary rent feature is used.
# The worker thread preserves suspended Python control flow, including nested
# card/payment/auction calls. GameState is a snapshot, not a resume/save file.

@dataclass(frozen=True)
class PlayerState:
    id: int
    cash: int
    position: int
    jailed: bool
    jail_attempts: int
    jail_cards: tuple
    bankrupt: bool
    properties: tuple
    net_worth: int
    liquidation_value: int
    strategy_name: str


@dataclass(frozen=True)
class GameState:
    players: tuple
    ownership: tuple
    development: tuple
    mortgages: tuple
    houses: int
    hotels: int
    chance_deck: tuple
    chest_deck: tuple
    round: int
    max_rounds: int
    current_turn: int
    doubles: int
    last_dice: int
    actor: int
    context: DecisionContext
    legal_actions: tuple

    @classmethod
    def capture(cls,game,actor,context,actions,max_rounds):
        players = tuple(PlayerState(p.id,p.cash,p.position,p.jailed,p.jail_attempts,
                     tuple(p.jail_cards),p.bankrupt,tuple(sorted(p.properties)),
                     game.net_worth(p),game.liquidation_value(p),p.strategy.name)
                     for p in game.players)
        return cls(players,tuple(s.owner or 0 for s in game.board),
                   tuple(s.buildings for s in game.board),tuple(s.mortgaged for s in game.board),
                   game.house_supply,game.hotel_supply,tuple(game.chance),tuple(game.chest),
                   game.round,max_rounds,game.current_turn,game.doubles_streak,game.last_dice,
                   actor,context,tuple(actions))


MDP_MAX_PLAYERS = 8
MDP_GROUP_NAMES = tuple(COLORS)+("Railroads","Utilities")
MDP_OWNABLE = tuple(i for i,s in enumerate(BOARD) if s.kind in ("street","railroad","utility"))
MDP_GROUP_MEMBERS = tuple(tuple(i for i in MDP_OWNABLE if BOARD[i].group == name) for name in MDP_GROUP_NAMES)
MDP_CASH_SCALE = 1500.0


def one_hot(index,size):
    arr = [0.0]*size
    if 0 <= index < size: arr[index] = 1.0
    return arr


def relative_id(pid,actor,n):
    # 0 denotes bank/no player; 1 denotes learner, then clockwise seats.
    return 0 if not pid else (pid-actor)%n+1


def money_feature(value):
    # Monotone compression without clipping extreme balances or signed offers.
    return math.copysign(math.log1p(abs(value)/MDP_CASH_SCALE),value)


def encode_state(state):
    """Fixed length public feature vector, relative to the acting player.
    Never reads either deck order or strategy identities. Static deed prices,
    rent schedules and costs are constant for a given property index.
    """
    n = len(state.players); actor = state.actor
    f = [state.round/max(1,state.max_rounds),math.log1p(state.max_rounds)/10,
         state.houses/32,state.hotels/12,state.doubles/3,state.last_dice/12,
         n/MDP_MAX_PLAYERS,sum(not p.bankrupt for p in state.players)/MDP_MAX_PLAYERS,
         sum(state.ownership[i]==0 for i in MDP_OWNABLE)/28]
    f += one_hot(relative_id(state.current_turn,actor,n),MDP_MAX_PLAYERS+1)
    ctx = state.context
    f += one_hot(DECISION_PHASES.index(ctx.phase),len(DECISION_PHASES))
    f += one_hot(ctx.property_index+1,41)+one_hot(ctx.other_property+1,41)
    f += one_hot(relative_id(ctx.partner,actor,n),MDP_MAX_PLAYERS+1)
    f += [money_feature(ctx.amount),ctx.remaining/MDP_MANAGEMENT_LIMIT,ctx.builds/MAX_BUILDS_PER_TURN]
    f += [float(i in ctx.touched) for i in MDP_OWNABLE]
    # Reason categories carry the public source of pending obligations.
    reasons = ("rent", "tax", "jail", "mortgage", "card", "other")
    r = ctx.reason.lower()
    rcat = ("rent" if r.startswith("rent") else "tax" if "tax" in r else
            "jail" if "jail" in r else "mortgage" if "mortgage" in r else
            "card" if r and r != "payment" else "other")
    f += one_hot(reasons.index(rcat),len(reasons))
    # Pad empty seats to support the same architecture for 2-8 players.
    for offset in range(MDP_MAX_PLAYERS):
        if offset >= n:
            f += [0.0]*(12+40+len(MDP_GROUP_NAMES))
            continue
        p = state.players[(actor-1+offset)%n]
        counts = [sum(state.ownership[i]==p.id for i in members) for members in MDP_GROUP_MEMBERS]
        complete = sum(c==len(m) for c,m in zip(counts,MDP_GROUP_MEMBERS))
        f += [1.0,float(p.bankrupt),money_feature(p.cash),money_feature(p.net_worth),
              money_feature(p.liquidation_value),float(p.jailed),p.jail_attempts/3,
              float("chance" in p.jail_cards),float("chest" in p.jail_cards),
              len(p.properties)/28,complete/len(MDP_GROUP_NAMES),offset/MDP_MAX_PLAYERS]
        f += one_hot(p.position,40)
        f += [c/len(m) for c,m in zip(counts,MDP_GROUP_MEMBERS)]
    for i in MDP_OWNABLE:
        f += one_hot(relative_id(state.ownership[i],actor,n),MDP_MAX_PLAYERS+1)
        f += [state.development[i]/5,float(state.mortgages[i])]
    return np.asarray(f,dtype=np.float32)


def encode_action(a,actor,n):
    """Descriptor features let a future Q-network score dynamic trade menus.
    Slot numbers themselves have no stable semantics across observations.
    """
    return np.asarray(one_hot(ACTION_KINDS.index(a.kind),len(ACTION_KINDS))
        +one_hot(a.primary+1,41)+one_hot(a.secondary+1,41)
        +one_hot(relative_id(a.partner,actor,n),MDP_MAX_PLAYERS+1)
        +[money_feature(a.cash)],dtype=np.float32)


MDP_ACTION_FEATURES = len(ACTION_KINDS)+82+MDP_MAX_PLAYERS+1+1


@dataclass(frozen=True)
class DecisionObservation:
    state: np.ndarray
    action_features: np.ndarray
    action_mask: np.ndarray
    actions: tuple
    phase: str


def observation_from_state(state):
    actions = state.legal_actions
    if len(actions)>MDP_MAX_ACTIONS: raise ValueError("Action menu exceeds configured capacity")
    features = np.zeros((MDP_MAX_ACTIONS,MDP_ACTION_FEATURES),dtype=np.float32)
    mask = np.zeros(MDP_MAX_ACTIONS,dtype=bool)
    for i,a in enumerate(actions):
        features[i] = encode_action(a,state.actor,len(state.players)); mask[i] = True
    vector = encode_state(state)
    for arr in (vector,features,mask): arr.setflags(write=False)
    return DecisionObservation(vector,features,mask,actions,state.context.phase)


class _EpisodeClosed(Exception):
    pass


class MonopolyEnv:
    """Synchronous reset/step API wrapping the original single game engine.

    A worker pauses at real learner choices, preserving all in-progress game
    mechanics. No opponent/private card data is returned in observations.
    `step(index_or_Action)` rejects masked actions before resuming the engine.
    Terminal observations have no legal actions; reward is 0 or 1.
    Call close() or use a context manager when abandoning an episode.
    One environment instance is intended for one controlling thread.
    """
    def __init__(self,opponents=None,max_rounds=None,rotate=True,check_invariants=False):
        self.opponents = tuple(MDP_OPPONENTS if opponents is None else opponents)
        if not 1 <= len(self.opponents) <= 7 or "Learning Agent" in self.opponents:
            raise ValueError("Specify 1-7 fixed opponent strategies")
        for name in self.opponents: make_strategy(name)
        self.max_rounds = MAX_ROUNDS if max_rounds is None else int(max_rounds)
        if self.max_rounds < 1: raise ValueError("max_rounds must be positive")
        self.rotate = rotate
        self.check_invariants = check_invariants
        self.episode = 0; self._thread = None; self._obs = None; self._snapshot = None
        self.done = True

    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def close(self):
        if self._thread is not None:
            if self._thread.is_alive():
                self._actions.put(None)
                self._thread.join()
            self._thread = None
        self.done = True; self._obs = None; self._snapshot = None

    def reset(self,seed=None,seat=None):
        self.close()
        seed = experiment_seed(MDP_SEED_BLOCK)+self.episode if seed is None else int(seed)
        n = len(self.opponents)+1
        seat = (self.episode%n if self.rotate else 0) if seat is None else int(seat)
        if not 0 <= seat < n: raise ValueError("seat is zero-indexed")
        self.episode += 1
        lineup = list(self.opponents); lineup.insert(seat,"Learning Agent")
        self.learner_id = seat+1
        self.game = MonopolyGame(lineup,seed=seed)
        self._events = queue.Queue(); self._actions = queue.Queue()
        self.done = False
        self.game.decision_callback = self._pause
        if self.check_invariants:
            # Per-turn checks without changing global CHECK_INVARIANTS.
            orig_turn = self.game.take_turn; orig_trade = self.game.trade
            def checked_turn(p):
                orig_turn(p); self.game.assert_invariants()
            def checked_trade():
                result=orig_trade(); self.game.assert_invariants(); return result
            self.game.take_turn=checked_turn; self.game.trade=checked_trade
        self._thread = threading.Thread(target=self._run,name="Monopoly episode",daemon=True)
        self._thread.start()
        obs,_,_,_=self._receive()
        return obs

    def _pause(self,game,p,ctx,actions):
        if p.id != self.learner_id: raise RuntimeError("Unexpected external actor")
        snapshot = GameState.capture(game,p.id,ctx,actions,self.max_rounds)
        self._events.put(("decision",snapshot,None))
        action = self._actions.get()
        if action is None: raise _EpisodeClosed()
        return action

    def _run(self):
        try:
            winner = self.game.run(max_rounds=self.max_rounds)
            self.game.assert_invariants()
            p = self.game.player_by_id(self.learner_id)
            won = winner is not None and winner.id==p.id
            # Keep 'bankrupt' distinct from 'unresolved' even when opponents
            # continue beyond elimination. Terminal reward remains zero.
            info = {"won":won,"bankrupt":p.bankrupt,"unresolved":winner is None,
                    "winner_id":winner.id if winner else None,"rounds":self.game.round,
                    "net_worth":self.game.net_worth(p),"cash":p.cash,
                    "seat":p.id,"seed":self.game.seed,
                    "financial_metrics":dict(self.game.learning_metrics)}
            terminal = GameState.capture(self.game,p.id,DecisionContext("terminal"),(),self.max_rounds)
            self._events.put(("terminal",terminal,info))
        except _EpisodeClosed:
            return
        except BaseException as e:
            self._events.put(("error",e,None))

    def _receive(self):
        kind,value,info=self._events.get()
        if kind=="error":
            self.close(); raise RuntimeError("Monopoly episode failed") from value
        self._snapshot=value
        self._obs=observation_from_state(value)
        self.done=kind=="terminal"
        self.last_info=info or {"phase":value.context.phase,"round":value.round}
        if self.done:
            self._thread.join(); self._thread=None
        return self._obs,float(self.done and self.last_info.get("won",False)),self.done,self.last_info.copy()

    def get_state(self):
        """Diagnostic full snapshot only; NEVER supply this to the neural net."""
        if self._snapshot is None: raise RuntimeError("Call reset first")
        return self._snapshot

    def get_observation(self):
        if self._obs is None: raise RuntimeError("Call reset first")
        return self._obs

    def get_legal_actions(self):
        return self.get_observation().actions

    def get_action_mask(self):
        return self.get_observation().action_mask

    def step(self,action):
        if self.done: raise RuntimeError("Episode is terminal; call reset()")
        legal=self.get_legal_actions()
        if isinstance(action,(int,np.integer)) and not isinstance(action,(bool,np.bool_)):
            if not 0 <= int(action) < len(legal): raise ValueError("Action index is masked or out of range")
            action=legal[int(action)]
        if not isinstance(action,Action) or action not in legal:
            raise ValueError("Action is not in the current legal menu")
        self._actions.put(action)
        return self._receive()


def random_policy_index(obs,rng):
    """Same stop/continue convention as Coin Flip, independent RNG for testing."""
    stop = next((i for i,a in enumerate(obs.actions) if a.kind=="stop"),None)
    if stop is not None and len(obs.actions)>1:
        return stop if rng.random()<.5 else rng.choice([i for i in range(len(obs.actions)) if i!=stop])
    return rng.randrange(len(obs.actions))


def run_mdp_smoke_test(n_games=None,max_rounds=None):
    """Integration test, NOT neural training or a reliable strategy comparison."""
    n_games = MDP_TEST_GAMES if n_games is None else n_games
    max_rounds = MDP_TEST_MAX_ROUNDS if max_rounds is None else max_rounds
    rows=[]; counts=Counter(); actions=Counter(); first_obs=None
    with MonopolyEnv(max_rounds=max_rounds,check_invariants=True) as env:
        for k in range(n_games):
            seed=experiment_seed(MDP_SEED_BLOCK)+k
            rng=random.Random(seed+SEED_BLOCK)
            obs=env.reset(seed=seed); total_reward=0.; decisions=0
            if first_obs is None: first_obs=obs
            while not env.done:
                counts[obs.phase]+=1
                index=random_policy_index(obs,rng); actions[obs.actions[index].kind]+=1
                obs,reward,done,info=env.step(index); total_reward+=reward; decisions+=1
            info=env.last_info
            # Edge case: no learner decisions before terminal, e.g. very short cutoff.
            if decisions==0: total_reward=float(info["won"])
            assert total_reward==float(info["won"])
            assert not obs.action_mask.any()
            rows.append((k+1,seed,info["seat"],decisions,info["rounds"],info["won"],info["bankrupt"],info["unresolved"],total_reward,info["net_worth"]))
            print(f"MDP smoke game {k+1}/{n_games}: {decisions} decisions, reward={total_reward:g}",flush=True)
    write_csv("mdp_smoke_games.csv",("game","seed","seat","decisions","rounds","won","bankrupt","unresolved","total_reward","net_worth"),rows)
    write_csv("mdp_decision_counts.csv",("phase","count"),[(x,counts[x]) for x in DECISION_PHASES])
    write_csv("mdp_action_counts.csv",("action_kind","count"),[(x,actions[x]) for x in ACTION_KINDS])
    if first_obs is not None:
        path=output_dir()/"mdp_specification.txt"
        path.write_text(f"Full simulator state: board, all players, ordered decks, time and suspended continuation.\n"
            f"Observation: public relative-seat encoding; {first_obs.state.size} features.\n"
            f"Action candidate matrix: {first_obs.action_features.shape}; legal mask: {first_obs.action_mask.shape}.\n"
            f"Action kinds: {', '.join(ACTION_KINDS)}\n"
            f"Decision phases: {', '.join(DECISION_PHASES)}\n"
            f"Reward: 1 for win, 0 otherwise; gamma={MDP_GAMMA}; cutoff={max_rounds} rounds in smoke test.\n"
            f"Opponents: {', '.join(MDP_OPPONENTS)}; seat rotates.\n"
            f"Smoke test only: {n_games} games, {sum(counts.values())} decisions.\n"
            f"Hidden decks/opponent identities excluded; partially observable policy approximation.\n"
            f"Candidate slots change meaning; use action descriptors for Q-network.\n",encoding="utf-8")
    return rows,counts,actions


def run_rule_tests():
    """Deterministic rule tests plus randomized invariant checks; no result files changed."""
    import unittest
    from unittest.mock import patch

    class RuleTests(unittest.TestCase):
        def game(self, lineup=None):
            return MonopolyGame(lineup or [RATIONAL]*4, seed=123)

        def deed(self, g, p, i):
            self.assertTrue(g.buy_deed(p,i,0,via="test fixture"))

        def rolls(self, g, *values):
            g.roll = iter(values).__next__

        def test_01_dataset(self):
            b=make_board()
            self.assertEqual(len(load_street_data()),22)
            self.assertEqual(len(b),40)
            self.assertEqual(b[16].name,"St. James Place")
            self.assertEqual(b[18].name,"Tennessee Avenue")
            self.assertEqual(b[1].group,"Brown")
            self.assertEqual(b[39].group,"Dark Blue")
            self.assertEqual(b[39].rents,(50,200,600,1400,1700,2000))
            self.assertEqual(sum(x.kind in ("street","railroad","utility") for x in b),28)
            b[39].owner=4
            self.assertIsNone(make_board()[39].owner)

        def test_02_go_and_free_parking(self):
            g=self.game(); p=g.players[0]
            p.position=39; g.move_steps(p,1); self.assertEqual((p.position,p.cash),(0,1700))
            p.position=20; g.land(p,7); self.assertEqual(p.cash,1700)
            g.move_steps(p,-3); self.assertEqual((p.position,p.cash),(17,1700))

        def test_03_three_doubles(self):
            g=self.game(["Never Buy"]*2); p=g.players[0]
            g.chest.remove("bank_error"); g.chest.insert(0,"bank_error")
            self.rolls(g,(2,True),(2,True),(2,True)); g.take_turn(p)
            self.assertTrue(p.jailed); self.assertEqual(p.position,10)
            self.assertEqual(sum(g.landings),3); g.assert_invariants()

        def test_04_early_jail_payment_and_extra_roll(self):
            g=self.game(); p=g.players[0]; g.send_to_jail(p)
            # Early bot pays, rolls doubles, and gets a second roll.
            self.rolls(g,(2,True),(7,False)); g.take_turn(p)
            self.assertFalse(p.jailed); self.assertEqual(p.position,19)
            self.assertEqual(sum(g.landings),2)
            self.assertEqual(p.cash,1500-50-150-200)

        def test_05_jail_card_voluntary(self):
            g=self.game(); p=g.players[0]; g.send_to_jail(p)
            g.chance.remove("jail_free"); p.jail_cards.append("chance")
            self.rolls(g,(10,False)); g.take_turn(p)
            self.assertEqual((p.position,p.cash,p.jailed),(20,1500,False))
            self.assertIn("jail_free",g.chance); g.assert_invariants()

        def test_06_jail_doubles_escape_no_extra_roll(self):
            g=self.game(["Never Buy"]*2); p=g.players[0]; g.send_to_jail(p)
            self.rolls(g,(10,True)); g.take_turn(p)
            self.assertEqual((p.position,p.jailed,p.cash),(20,False,1500))
            self.assertEqual(sum(g.landings),1)

        def test_07_third_jail_attempt(self):
            g=self.game(["Never Buy"]*2); p=g.players[0]; g.send_to_jail(p)
            self.rolls(g,(7,False),(7,False),(9,False))
            g.take_turn(p); g.take_turn(p)
            self.assertEqual((p.jailed,p.jail_attempts),(True,2))
            g.take_turn(p); self.assertEqual((p.position,p.jailed,p.cash),(19,False,1450))
            g.assert_invariants()

        def test_08_go_to_jail_and_salary(self):
            g=self.game(); p=g.players[0]; p.position=30; g.land(p,7)
            self.assertEqual((p.position,p.cash,p.jailed),(10,1500,True))

        def test_09_rent_and_mortgages(self):
            g=self.game(); p=g.players[0]; self.deed(g,p,1); self.deed(g,p,3)
            self.assertEqual(g.current_rent(g.board[1],7),4)
            nw=g.net_worth(p); lv=g.liquidation_value(p)
            self.assertTrue(g.mortgage_deed(p,1)); self.assertEqual(g.net_worth(p),nw)
            self.assertEqual(g.liquidation_value(p),lv)
            self.assertEqual(g.current_rent(g.board[1],7),0)
            self.assertEqual(g.current_rent(g.board[3],7),8)
            self.assertTrue(g.unmortgage_deed(p,1)); self.assertEqual(g.net_worth(p),nw-3)
            g.assert_invariants()

        def test_10_railroads_utilities_and_special_card(self):
            g=self.game(["Never Buy"]*2); a,b=g.players
            for i in (5,15,25,35,12,28): self.deed(g,a,i)
            self.assertEqual(g.current_rent(g.board[5],7),200)
            self.assertEqual(g.current_rent(g.board[5],7,2),400)
            self.assertEqual(g.current_rent(g.board[12],7),70)
            b.position=7; g.chance.remove("nearest_utility"); g.chance.insert(0,"nearest_utility")
            self.rolls(g,(9,False)); g.land(b,7)
            self.assertEqual((b.position,b.cash),(12,1410))
            self.assertEqual(g.rent_collected[12],90); g.assert_invariants()

        def test_11_auction_decliner_can_bid(self):
            g=self.game(["All-In","Never Buy"]); a,b=g.players
            # Decliner a remains eligible; no other bid -> minimum $10.
            self.assertTrue(g.auction(39)); self.assertEqual(g.board[39].owner,a.id)
            self.assertEqual(a.cash,1490); g.assert_invariants()

        def test_12_bankruptcy_bank_auction(self):
            g=self.game(["All-In","Never Buy","All-In"]); a,b,c=g.players
            self.deed(g,a,5); g.mortgage_deed(a,5); a.cash=0
            g.charge(a,1000,reason="tax")
            self.assertTrue(a.bankrupt); self.assertEqual(g.board[5].owner,c.id)
            self.assertFalse(g.board[5].mortgaged); self.assertEqual(c.cash,1490)
            g.assert_invariants()

        def test_13_bankruptcy_creditor_transfer(self):
            g=self.game(); a,b=g.players[:2]; self.deed(g,a,5)
            g.mortgage_deed(a,5); a.cash=17
            g.chest.remove("jail_free"); a.jail_cards.append("chest")
            paid=g.charge(a,1000,b,"rent")
            self.assertEqual(paid,17); self.assertTrue(a.bankrupt)
            self.assertEqual(g.board[5].owner,b.id); self.assertTrue(g.board[5].mortgaged)
            self.assertEqual(b.cash,1500+17-10); self.assertIn("chest",b.jail_cards)
            g.assert_invariants()

        def test_14_even_building_and_sale(self):
            g=self.game(); p=g.players[0]; self.deed(g,p,1); self.deed(g,p,3)
            self.assertTrue(g.place_building(p,1)); self.assertFalse(g.place_building(p,1))
            self.assertFalse(g.mortgage_deed(p,3)); self.assertFalse(g.tradeable(3))
            self.assertTrue(g.place_building(p,3)); self.assertTrue(g.sell_one_building(p))
            self.assertEqual(g.house_supply,31); g.assert_invariants()

        def test_15_hotel_exchange_and_group_liquidation(self):
            g=self.game(); a,b=g.players[:2]; a.cash=b.cash=100000
            for i in (1,3): self.deed(g,a,i)
            for _ in range(5):
                for i in (1,3): self.assertTrue(g.place_building(a,i))
            self.assertEqual((g.house_supply,g.hotel_supply),(32,10))
            for group in ("Light Blue","Pink","Dark Blue"):
                for i in g.groups[group]: self.deed(g,b,i)
                for _ in range(4):
                    for i in g.groups[group]: self.assertTrue(g.place_building(b,i))
            self.assertEqual(g.house_supply,0)
            cash=a.cash; self.assertTrue(g.sell_one_building(a))
            self.assertEqual(a.cash-cash,250)
            self.assertEqual(g.hotel_supply,12); self.assertEqual(g.board[1].buildings,0)
            g.assert_invariants()

        def test_16_trade_and_transfer_interest(self):
            g=self.game(); a,b=g.players[:2]; self.deed(g,a,5); self.deed(g,b,16)
            g.mortgage_deed(b,16); casha,cashb=a.cash,b.cash
            self.assertTrue(g.execute_trade(a,b,5,16,25))
            self.assertEqual((g.board[5].owner,g.board[16].owner),(b.id,a.id))
            self.assertEqual(a.cash,casha-25-9); self.assertEqual(b.cash,cashb+25)
            self.assertFalse(g.execute_trade(a,b,16,5,100000))
            g.assert_invariants()

        def test_17_mutually_beneficial_bot_trade(self):
            g=self.game(["Reserve Bot","Reserve Bot"]); a,b=g.players
            for i in (16,18,1): self.deed(g,a,i)
            for i in (19,3): self.deed(g,b,i)
            self.assertTrue(g.trade()); self.assertTrue(g.has_group(a,"Orange"))
            self.assertTrue(g.has_group(b,"Brown")); g.assert_invariants()

        def test_18_card_back_three_recursive(self):
            g=self.game(["Never Buy"]*2); p=g.players[0]; p.position=36
            g.chance.remove("back_three"); g.chance.insert(0,"back_three")
            g.chest.remove("go"); g.chest.insert(0,"go")
            g.land(p,7); self.assertEqual((p.position,p.cash),(0,1700)); g.assert_invariants()

        def test_19_late_jail_policy(self):
            g=self.game(); a,b=g.players[:2]
            for i in g.ownable: self.deed(g,b,i)
            g.send_to_jail(a); self.assertEqual(a.strategy.jail_action(g,a),"roll")
            g.assert_invariants()

        def test_20_scarce_building_auction(self):
            g=self.game(); a,b,c=g.players[:3]
            for p in (a,b,c): p.cash=100000
            # Consume 31 houses on four groups: 12+12+7; last house contested.
            for group in ("Light Blue","Pink","Yellow"):
                for i in g.groups[group]: self.deed(g,c,i)
            for group in ("Light Blue","Pink"):
                for _ in range(4):
                    for i in g.groups[group]: self.assertTrue(g.place_building(c,i))
            for _ in range(2):
                for i in g.groups["Yellow"]: self.assertTrue(g.place_building(c,i))
            self.assertTrue(g.place_building(c,g.groups["Yellow"][0]))
            for i in (1,3): self.deed(g,a,i)
            for i in (37,39): self.deed(g,b,i)
            self.assertEqual(g.house_supply,1); self.assertTrue(g.buy_one_building(a))
            self.assertEqual(g.house_supply,0); self.assertEqual(sum(g.board[i].buildings for i in (37,39)),1)
            g.assert_invariants()

        def test_21_randomized_game_invariants(self):
            with patch(__name__+".CHECK_INVARIANTS",True):
                for i in range(80):
                    lineup=[RATIONAL]*4 if i%2==0 else FOCAL
                    g=MonopolyGame(lineup,seed=1000+i)
                    g.run(max_rounds=300); g.assert_invariants()

        def test_22_reserve_auction_and_trade(self):
            g=self.game(["Reserve Bot","Never Buy"]); a=g.players[0]
            a.cash=200
            self.assertFalse(a.strategy.wants_to_buy(g,a,g.board[12]))
            self.assertEqual(a.strategy.auction_ceiling(g,a,g.board[12]),80)
            self.assertTrue(g.auction(12)); self.assertEqual(a.cash,190)
            # Actual trade cash, not printed price, determines affordability.
            b=g.players[1]; self.deed(g,b,28)
            self.assertFalse(a.strategy.wants_to_buy(g,a,g.board[28]))
            self.assertTrue(a.strategy.accepts_trade(g,a,28,None,-25))

        def test_23_all_in_reserve_removed(self):
            g=self.game(["All-In","Never Buy"]); a=g.players[0]
            self.deed(g,a,5); g.mortgage_deed(a,5); a.cash=110
            g.invest(a); self.assertEqual(a.cash,0); self.assertFalse(g.board[5].mortgaged)
            self.assertEqual(a.strategy.trade_reserve(a),0)
            self.deed(g,g.players[1],12)
            self.assertTrue(a.strategy.accepts_trade(g,a,12,None,0))

        def test_24_specialized_development(self):
            g=self.game(["Railroad Tycoon","Diehard"]); a,b=g.players
            for i in (1,3): self.deed(g,a,i)
            for i in (16,18,19,37,39): self.deed(g,b,i)
            b.strategy=Diehard(("Orange",))
            self.assertEqual(g.building_choices(a),[])
            self.assertTrue(g.building_choices(b))
            self.assertTrue(all(g.board[x[2]].group=="Orange" for x in g.building_choices(b)))
            self.assertFalse(a.strategy.allows_acquisition(g.board[1]))
            self.assertTrue(a.strategy.allows_acquisition(g.board[5]))

        def test_25_movement_batches_exact(self):
            x=movement_batch(101,123); y=movement_batch(101,123)
            self.assertEqual(x.sum(),101); self.assertEqual(x[30],0)
            np.testing.assert_array_equal(x,y)
            self.assertAlmostEqual(t95(9),2.262)

        def test_26_markov_and_reference_units(self):
            P,*_=build_chain(); keep=reachable_from(P,0); pi=stationary(P[np.ix_(keep,keep)])
            self.assertEqual(len(keep),120)
            self.assertTrue(np.allclose(P.sum(axis=1),1))
            self.assertAlmostEqual(pi.sum(),1)
            self.assertTrue(np.allclose(pi@P[np.ix_(keep,keep)],pi))
            self.assertEqual(len(ASH_BISHOP_LANDINGS),40)
            self.assertAlmostEqual(ASH_BISHOP_LANDINGS[30],.1122458)
            self.assertEqual(len(ASH_BISHOP_RENT),10)

        def test_27_disjoint_seed_blocks(self):
            starts=[experiment_seed(k) for k in range(8)]
            self.assertTrue(all(b-a==SEED_BLOCK for a,b in zip(starts,starts[1:])))

        def test_28_purchase_and_auction_actions(self):
            g=self.game(["Learning Agent","Reserve Bot"]); p=g.players[0]
            seen=[]
            def policy(game,actor,ctx,actions):
                seen.append((ctx.phase,actions))
                return next(a for a in actions if a.kind=="decline" or (a.kind=="bid" and a.cash==300))
            g.decision_callback=policy; p.position=5; g.land(p,7)
            self.assertEqual([x[0] for x in seen],["purchase","auction"])
            self.assertEqual(g.board[5].owner,p.id); self.assertEqual(p.cash,1299)
            self.assertTrue(any(a.cash==400 for a in seen[1][1]))
            p.cash=30
            self.assertTrue(all(a.cash<=30 for a in g.bid_actions(p,12)))
            self.assertTrue(any(a.cash==0 for a in g.bid_actions(p,12)))
            g.assert_invariants()

        def test_29_management_build_mortgage_and_stop(self):
            g=self.game(["Learning Agent","Reserve Bot"]); p=g.players[0]
            for i in (1,3,5): self.deed(g,p,i)
            chosen=[]
            script=iter([Action("mortgage",5),Action("build",1),Action("build",3),Action("stop")])
            def policy(game,actor,ctx,actions):
                a=next(script); self.assertIn(a,actions); chosen.append(a)
                if len(chosen)>1: self.assertNotIn(Action("unmortgage",5),actions)
                return a
            g.decision_callback=policy; g.invest(p)
            self.assertEqual((g.board[1].buildings,g.board[3].buildings),(1,1)); self.assertTrue(g.board[5].mortgaged)
            self.assertEqual(g.house_supply,30)
            g.decision_callback=lambda game,actor,ctx,actions: next(a for a in actions if a.kind=="unmortgage") if any(a.kind=="unmortgage" for a in actions) else Action("stop")
            g.invest(p); self.assertFalse(g.board[5].mortgaged); g.assert_invariants()

        def test_30_liquidation_uses_selected_assets(self):
            g=self.game(["Learning Agent","Reserve Bot"]); p,q=g.players
            for i in (1,3,5,39): self.deed(g,p,i)
            g.place_building(p,1); g.place_building(p,3); p.cash=0
            script=iter([Action("sell_building",3),Action("mortgage",39)])
            def policy(game,actor,ctx,actions):
                self.assertEqual((ctx.phase,ctx.amount,ctx.partner),("liquidation",200,q.id))
                a=next(script); self.assertIn(a,actions); return a
            g.decision_callback=policy; self.assertEqual(g.charge(p,200,q,"rent: test"),200)
            self.assertEqual(p.cash,25); self.assertTrue(g.board[39].mortgaged)
            self.assertFalse(g.board[5].mortgaged); self.assertEqual(g.board[3].buildings,0)
            g.assert_invariants()

        def test_31_jail_policy_chooses_both_card_types(self):
            g=self.game(["Learning Agent","Never Buy"]); p=g.players[0]
            g.send_to_jail(p)
            for kind in ("chance","chest"):
                getattr(g,kind).remove("jail_free"); p.jail_cards.append(kind)
            def policy(game,actor,ctx,actions):
                if ctx.phase=="jail":
                    self.assertIn(Action("jail_pay",cash=50),actions)
                    self.assertIn(Action("jail_roll"),actions)
                    self.assertIn(Action("jail_card_chance"),actions)
                    return Action("jail_card_chest")
                return Action("stop")
            g.decision_callback=policy; self.rolls(g,(10,False)); g.take_turn(p)
            self.assertFalse(p.jailed); self.assertEqual(p.jail_cards,["chance"]); self.assertIn("jail_free",g.chest)
            g.assert_invariants()

        def test_32_trade_candidate_and_acceptance(self):
            g=self.game(["Learning Agent","Reserve Bot"]); a,b=g.players
            self.deed(g,a,1); self.deed(g,b,5)
            options=g.trade_candidates(a)
            self.assertTrue(options); self.assertLessEqual(len(options),MDP_TRADE_CANDIDATES)
            self.assertEqual(len(options),len(set(options)))
            self.assertTrue(any(x.primary==1 and x.secondary==5 for x in options))
            # Offer a trade that violates heuristic valuation, yet it is legal.
            ctxs=[]
            def policy(game,actor,ctx,actions):
                ctxs.append(ctx); return next(x for x in actions if x.kind=="accept")
            g.decision_callback=policy
            self.assertTrue(g.respond_to_trade(a,b,5,1,-1000))
            self.assertEqual((ctxs[0].property_index,ctxs[0].other_property,ctxs[0].amount),(1,5,1000))
            self.assertTrue(g.execute_trade(b,a,5,1,-1000)); g.assert_invariants()

        def test_33_inheritance_choice(self):
            g=self.game(["Learning Agent","Reserve Bot","Reserve Bot"]); a,b,c=g.players
            self.deed(g,b,5); g.mortgage_deed(b,5); b.cash=0
            def policy(game,actor,ctx,actions):
                self.assertEqual(ctx.phase,"inheritance"); return next(x for x in actions if x.kind=="redeem_inherited")
            g.decision_callback=policy; g.bankrupt(b,a)
            self.assertEqual(g.board[5].owner,a.id); self.assertFalse(g.board[5].mortgaged)
            self.assertEqual(a.cash,1390); g.assert_invariants()

        def test_34_observation_privacy_and_mask(self):
            from dataclasses import replace
            g=self.game(["Learning Agent","Reserve Bot"]); p=g.players[0]
            acts=(Action("buy",5,cash=200),Action("decline",5))
            state=GameState.capture(g,p.id,DecisionContext("purchase",property_index=5,amount=200),acts,2000)
            obs=observation_from_state(state)
            changed=replace(state,chance_deck=tuple(reversed(state.chance_deck)),chest_deck=tuple(reversed(state.chest_deck)),players=tuple(replace(x,strategy_name="hidden") for x in state.players))
            np.testing.assert_array_equal(obs.state,observation_from_state(changed).state)
            self.assertEqual(obs.action_features.shape,(MDP_MAX_ACTIONS,MDP_ACTION_FEATURES))
            self.assertEqual(obs.action_mask.sum(),2); self.assertFalse(obs.action_mask[2:].any())
            self.assertFalse(np.array_equal(obs.action_features[0],obs.action_features[1]))
            self.assertEqual(obs.state.size,960)

        def test_35_env_invalid_action_reproducibility_and_close(self):
            with MonopolyEnv(max_rounds=10,check_invariants=True) as env:
                obs=env.reset(seed=321,seat=0)
                self.assertFalse(env.done)
                with self.assertRaises(ValueError): env.step(MDP_MAX_ACTIONS-1)
                with self.assertRaises(ValueError): env.step(Action("unknown"))
                np.testing.assert_array_equal(obs.state,env.get_observation().state)
                first=env.step(0)
                obs2=env.reset(seed=321,seat=0)
                np.testing.assert_array_equal(obs.state,obs2.state)
                self.assertEqual(obs.actions,obs2.actions)
                second=env.step(0)
                np.testing.assert_array_equal(first[0].state,second[0].state)
                self.assertEqual(first[1:3],second[1:3]); env.close(); self.assertTrue(env.done)

        def test_36_terminal_reward_win_loss_cutoff(self):
            # Controlled fixture: test reward mapping separately from gameplay.
            for scenario in ("win","loss","cutoff"):
                def fake_run(game,max_rounds=None):
                    p=next(x for x in game.players if isinstance(x.strategy,LearningStrategy))
                    q=next(x for x in game.players if x.id!=p.id)
                    game.choose(p,DecisionContext("purchase",property_index=5),[Action("decline",5)])
                    if scenario=="win": game.bankrupt(q,p); return p
                    if scenario=="loss": game.bankrupt(p,q); return q
                    game.round=max_rounds; return None
                with patch.object(MonopolyGame,"run",fake_run):
                    with MonopolyEnv(opponents=("Reserve Bot",),max_rounds=2) as env:
                        obs=env.reset(seed=22); obs,reward,done,info=env.step(0)
                        self.assertTrue(done); self.assertEqual(reward,float(scenario=="win"))
                        self.assertEqual(info["unresolved"],scenario=="cutoff")
                        self.assertEqual(info["bankrupt"],scenario=="loss")
                        self.assertFalse(obs.action_mask.any())
                        with self.assertRaises(RuntimeError): env.step(0)

        def test_37_coin_flip_routes_through_legal_menus(self):
            g=self.game(["Coin Flip","Reserve Bot"]); p=g.players[0]
            self.deed(g,p,1); self.deed(g,p,3); g.send_to_jail(p)
            self.rolls(g,(10,False)); g.take_turn(p)
            self.assertGreater(g.decision_counts[("Coin Flip","jail")],0)
            self.assertGreater(g.decision_counts[("Coin Flip","management")],0)
            g.assert_invariants()

        def test_38_scarcity_and_blocked_hotel_actions(self):
            g=self.game(["Reserve Bot","Learning Agent","Reserve Bot"]); a,b,c=g.players
            for p in g.players: p.cash=100000
            for group in ("Light Blue","Pink","Yellow"):
                for i in g.groups[group]: self.deed(g,c,i)
            for group in ("Light Blue","Pink"):
                for _ in range(4):
                    for i in g.groups[group]: g.place_building(c,i)
            for _ in range(2):
                for i in g.groups["Yellow"]: g.place_building(c,i)
            g.place_building(c,g.groups["Yellow"][0]); self.assertEqual(g.house_supply,1)
            for i in (1,3): self.deed(g,a,i)
            for i in (37,39): self.deed(g,b,i)
            def policy(game,actor,ctx,actions):
                self.assertEqual(ctx.phase,"scarcity"); return next(x for x in actions if x.kind=="scarcity_build")
            g.decision_callback=policy; self.assertTrue(g.buy_one_building(a))
            self.assertEqual(g.house_supply,0); self.assertEqual(sum(g.board[i].buildings for i in (37,39)),1)
            g.assert_invariants()

        def test_39_actual_win_through_env(self):
            # Diagnostic scripted policy against weak opponents. Not training.
            with MonopolyEnv(opponents=("Never Buy",)*3,max_rounds=300,check_invariants=True) as env:
                obs=env.reset(seed=2026)
                while not env.done:
                    def score(a):
                        if a.kind in ("buy","build","unmortgage","jail_pay","jail_card_chance","jail_card_chest","scarcity_build","redeem_inherited"): return 10
                        if a.kind=="bid": return 10 if a.cash==min(BOARD[a.primary].price,env.game.player_by_id(env.learner_id).cash) else -1
                        if a.kind in ("mortgage","sell_building","sell_group") and obs.phase=="liquidation": return 10
                        if a.kind in ("stop","reject","jail_roll","keep_mortgage"): return 1
                        return -10
                    i=max(range(len(obs.actions)),key=lambda i:score(obs.actions[i]))
                    obs,reward,done,info=env.step(i)
                self.assertEqual(reward,1.0); self.assertTrue(info["won"])
                self.assertFalse(obs.action_mask.any())

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RuleTests))
    return result.wasSuccessful()

# =====================================================================
# PHASE 4: ACTION-CONDITIONED DOUBLE DQN
# =====================================================================
# PyTorch is lazy-loaded: older analytical modes still need only numpy/matplotlib.
# The environment supplies the unshaped terminal reward; shaping is training-only.

def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError('Neural modes require PyTorch: pip install torch') from exc
    return torch


def neural_device(request=None):
    torch = require_torch()
    request = DQN_DEVICE if request is None else request
    if request == 'auto':
        request = 'cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'cpu')
    device = torch.device(request)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'mps' and not (hasattr(torch.backends,'mps') and torch.backends.mps.is_available()): raise RuntimeError('MPS requested but unavailable')
    torch.set_num_threads(max(1,min(DQN_CPU_THREADS,int(os.environ.get('NSLOTS',DQN_CPU_THREADS)))))
    return device


def make_q_network(state_dim, action_dim, hidden=None):
    torch = require_torch(); nn = torch.nn
    sh, ah, joint = DQN_HIDDEN if hidden is None else hidden
    def encoder(n, widths):
        layers=[]
        for width in widths:
            layers.extend((nn.Linear(n,width),nn.ReLU())); n=width
        return nn.Sequential(*layers)
    class ActionQNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.state_encoder=encoder(state_dim,sh)
            self.action_encoder=encoder(action_dim,ah)
            self.head=nn.Sequential(encoder(sh[-1]+ah[-1],joint),nn.Linear(joint[-1],1))
        def forward(self,states,actions):
            # states B x S, actions B x K x A; one shared scorer for all candidates.
            s=self.state_encoder(states).unsqueeze(1).expand(-1,actions.shape[1],-1)
            a=self.action_encoder(actions)
            return self.head(torch.cat((s,a),dim=-1)).squeeze(-1)
    return ActionQNetwork()


def pack_actions(obs):
    """Five int16 fields per legal candidate, no padding, no hidden state.
    Relative partner ID is read from the public one-hot encoding. Cash is exact.
    """
    out=np.empty((len(obs.actions),5),dtype=np.int16)
    partner_start=len(ACTION_KINDS)+82
    for i,a in enumerate(obs.actions):
        out[i]=(ACTION_KINDS.index(a.kind),a.primary+1,a.secondary+1,
                int(np.argmax(obs.action_features[i,partner_start:partner_start+MDP_MAX_PLAYERS+1])),a.cash)
    return out


def unpack_actions(packed):
    """Decode arbitrary leading dimensions into the Phase 3 feature encoding."""
    packed=np.asarray(packed,dtype=np.int16)
    shape=packed.shape[:-1]; p=packed.reshape(-1,5)
    f=np.zeros((len(p),MDP_ACTION_FEATURES),dtype=np.float32)
    rows=np.arange(len(p)); offsets=(0,len(ACTION_KINDS),len(ACTION_KINDS)+41,len(ACTION_KINDS)+82)
    for j,off in enumerate(offsets): f[rows,off+p[:,j]]=1
    cash=p[:,4].astype(np.float64)
    f[:,-1]=np.sign(cash)*np.log1p(np.abs(cash)/MDP_CASH_SCALE)
    return f.reshape(*shape,MDP_ACTION_FEATURES)


@dataclass(frozen=True)
class ReplayTransition:
    state: np.ndarray
    action: np.ndarray          # 5 packed fields for selected action
    reward: float               # accumulated n-step training reward
    next_state: np.ndarray
    next_actions: np.ndarray    # variable-length legal menu, packed
    done: bool
    discount: float             # gamma ** actual number of steps


class CompactReplay:
    def __init__(self,capacity):
        if capacity<1: raise ValueError('Replay capacity must be positive')
        self.capacity=capacity; self.data=[]; self.cursor=0
    def __len__(self): return len(self.data)
    def add(self,t):
        if len(self.data)<self.capacity: self.data.append(t)
        else: self.data[self.cursor]=t
        self.cursor=(self.cursor+1)%self.capacity
    def sample(self,n,rng): return rng.sample(self.data,n)
    def array_bytes(self):
        # Upper bound counting shared state arrays twice; excludes Python overhead.
        return sum(t.state.nbytes+t.action.nbytes+t.next_state.nbytes+t.next_actions.nbytes for t in self.data)
    def export(self):
        # Tensor-only representation so checkpoints can load with weights_only=True.
        torch=require_torch()
        return {'cursor':self.cursor,'rows':[(torch.tensor(t.state),torch.tensor(t.action),t.reward,
            torch.tensor(t.next_state),torch.tensor(t.next_actions),t.done,t.discount) for t in self.data]}
    def restore(self,record):
        if len(record['rows'])>self.capacity: raise ValueError('Checkpoint replay exceeds capacity')
        self.data=[ReplayTransition(s.numpy(),a.numpy(),r,ns.numpy(),na.numpy(),d,g) for s,a,r,ns,na,d,g in record['rows']]
        self.cursor=int(record['cursor'])


class NStepAccumulator:
    """Emit n-step transitions; flush every remaining prefix at terminal."""
    def __init__(self,n,gamma):
        from collections import deque
        if n<1: raise ValueError('n-step length must be positive')
        self.n=n; self.gamma=gamma; self.pending=deque()
    def push(self,t):
        self.pending.append(t); emitted=[]
        while len(self.pending)>=self.n or (t.done and self.pending):
            first=self.pending[0]; reward=0.; discount=1.
            for k,item in enumerate(self.pending):
                reward+=discount*item.reward; discount*=self.gamma
                if item.done or k+1>=self.n: break
            emitted.append(ReplayTransition(first.state,first.action,reward,item.next_state,item.next_actions,item.done,discount))
            self.pending.popleft()
        return emitted


def financial_potential(snapshot,terminal=False,scale=None):
    if terminal: return 0.
    scale=DQN_SHAPING_SCALE if scale is None else scale
    total=sum(p.net_worth for p in snapshot.players)
    own=snapshot.players[snapshot.actor-1].net_worth
    return scale*own/total if total>0 else 0.


def training_reward(base,phi,next_phi,gamma,mode):
    if mode=='terminal': return float(base)
    if mode=='potential': return float(base)+gamma*next_phi-phi
    raise ValueError('Reward mode must be terminal or potential')


def double_dqn_targets(online,target,next_states,next_actions,mask,rewards,discounts,done):
    torch=require_torch()
    # Evaluate only nonterminal rows; terminal masks are intentionally empty.
    with torch.no_grad():
        y=rewards.clone(); active=~done
        if active.any():
            m=mask[active]
            if not m.any(dim=1).all(): raise RuntimeError('Nonterminal replay item lacks legal actions')
            scores=online(next_states[active],next_actions[active]).masked_fill(~m,-torch.inf)
            index=scores.argmax(dim=1,keepdim=True)
            chosen=next_actions[active].gather(1,index.unsqueeze(-1).expand(-1,1,next_actions.shape[-1]))
            future=target(next_states[active],chosen).squeeze(1)
            y[active]+=discounts[active]*future
        return y


class DQNAgent:
    def __init__(self,state_dim,device,seed,hidden=None):
        torch=require_torch(); self.device=device; self.state_dim=state_dim
        self.hidden=tuple(tuple(x) for x in (DQN_HIDDEN if hidden is None else hidden))
        torch.manual_seed(seed)
        if device.type=='cuda': torch.cuda.manual_seed_all(seed)
        self.online=make_q_network(state_dim,MDP_ACTION_FEATURES,self.hidden).to(device)
        self.target=make_q_network(state_dim,MDP_ACTION_FEATURES,self.hidden).to(device)
        self.target.load_state_dict(self.online.state_dict()); self.target.requires_grad_(False); self.target.eval()
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=DQN_LR)
        self.updates=0; self.rng=random.Random(seed); self.replay_rng=random.Random(seed+1_000_000)
    def select(self,obs,epsilon=0.):
        if not obs.actions: raise ValueError('Cannot select terminal action')
        if epsilon>0 and self.rng.random()<epsilon: return self.rng.randrange(len(obs.actions))
        torch=require_torch()
        with torch.no_grad():
            s=torch.tensor(obs.state,device=self.device).unsqueeze(0)
            a=torch.tensor(obs.action_features[:len(obs.actions)],device=self.device).unsqueeze(0)
            q=self.online(s,a)[0]
            if not torch.isfinite(q).all(): raise RuntimeError('Nonfinite Q values')
            return int(q.argmax().item())
    def update(self,replay,batch_size,target_interval):
        torch=require_torch(); batch=replay.sample(batch_size,self.replay_rng)
        k=max(1,max(len(t.next_actions) for t in batch))
        packed=np.zeros((len(batch),k,5),dtype=np.int16); mask=np.zeros((len(batch),k),dtype=bool)
        for i,t in enumerate(batch):
            n=len(t.next_actions); packed[i,:n]=t.next_actions; mask[i,:n]=True
        def tensor(x,dtype=None): return torch.as_tensor(x,dtype=dtype,device=self.device)
        s=tensor(np.stack([t.state for t in batch])); a=tensor(unpack_actions(np.stack([t.action for t in batch]))[:,None,:])
        ns=tensor(np.stack([t.next_state for t in batch])); na=tensor(unpack_actions(packed)); m=tensor(mask)
        r=tensor([t.reward for t in batch],torch.float32); g=tensor([t.discount for t in batch],torch.float32); d=tensor([t.done for t in batch],torch.bool)
        y=double_dqn_targets(self.online,self.target,ns,na,m,r,g,d)
        pred=self.online(s,a).squeeze(1)
        loss=torch.nn.functional.smooth_l1_loss(pred,y)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        self.optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(),DQN_GRAD_CLIP,error_if_nonfinite=True)
        self.optimizer.step(); self.updates+=1
        if self.updates%target_interval==0: self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())


def dqn_epsilon(episode,planned_games):
    fraction=min(1.,episode/max(1,planned_games*DQN_DECAY_FRACTION))
    return DQN_EPS_START+(DQN_EPS_END-DQN_EPS_START)*fraction


def neural_paths(test=False):
    root=project_root() / (DQN_TEST_DIR if test else DQN_OUTPUT_DIR)
    root.mkdir(parents=True,exist_ok=True)
    return root


def atomic_torch_save(record,path):
    torch=require_torch(); temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(record,temp); temp.replace(path)


def read_checkpoint(path):
    torch=require_torch()
    return torch.load(path,map_location='cpu',weights_only=True)


def dqn_signature(opponents,max_rounds,n_step,batch,warmup,target_interval,planned_games):
    import hashlib
    return dict(version=1,opponents=list(opponents),max_rounds=max_rounds,n_step=n_step,batch=batch,
        warmup=warmup,target_interval=target_interval,planned_games=planned_games,gamma=MDP_GAMMA,
        reward=DQN_REWARD_MODE,scale=DQN_SHAPING_SCALE,hidden=[list(x) for x in DQN_HIDDEN],
        lr=DQN_LR,capacity=DQN_REPLAY_CAPACITY,update_every=DQN_UPDATE_EVERY,seed=MODEL_SEED, training_seed_start=training_seed(),
        eps_start=DQN_EPS_START,eps_end=DQN_EPS_END,decay=DQN_DECAY_FRACTION,
        diehard=list(DIEHARD_COLORS),data_sha256=hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        action_kinds=list(ACTION_KINDS),phases=list(DECISION_PHASES),max_actions=MDP_MAX_ACTIONS,
        management_limit=MDP_MANAGEMENT_LIMIT,trade_candidates=MDP_TRADE_CANDIDATES,
        auction_fractions=list(MDP_AUCTION_FRACTIONS),grad_clip=DQN_GRAD_CLIP,
        auctions=AUCTIONS_ON,trading=TRADING_ON,trade_every=TRADE_EVERY_N_ROUNDS,
        validation_games=DQN_VALIDATION_GAMES,validation_every=DQN_VALIDATION_EVERY,
        purchase_reserve=PURCHASE_RESERVE,development_reserve=DEVELOPMENT_RESERVE,
        jail_fraction=JAIL_EARLY_UNOWNED_FRACTION,trade_group_bonus=TRADE_GROUP_BONUS,
        trade_near_bonus=TRADE_NEAR_GROUP_BONUS,trade_increment=TRADE_CASH_INCREMENT,
        trade_max=TRADE_MAX_CASH,max_builds=MAX_BUILDS_PER_TURN,auction_open=AUCTION_OPENING_BID,
        starting_cash=STARTING_CASH,go_salary=GO_SALARY,jail_fine=JAIL_FINE,implementation_sha256=hashlib.sha256(Path(__file__).read_text(encoding="utf-8").split("# BOARD ",1)[1].encode()).hexdigest())


def save_model(agent,path,signature):
    atomic_torch_save(dict(version=1,state_dim=agent.state_dim,action_dim=MDP_ACTION_FEATURES,
        hidden=[list(x) for x in agent.hidden],online=agent.online.state_dict(),signature=signature),path)


def load_model(path,device):
    record=read_checkpoint(path)
    if record['version']!=1 or record['action_dim']!=MDP_ACTION_FEATURES: raise ValueError('Incompatible model format')
    agent=DQNAgent(record['state_dim'],device,RANDOM_SEED,record['hidden'])
    agent.online.load_state_dict(record['online']); agent.target.load_state_dict(record['online']); agent.online.eval()
    return agent,record['signature']


def metric_total(info,category):
    return sum(v for (kind,_),v in info["financial_metrics"].items() if kind==category)


def csv_to(root,name,header,rows):
    with (root/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)


class PolicyDiagnostics:
    """Aggregate opportunities/actions, never retain full trajectories on disk."""
    def __init__(self): self.counts=Counter()
    def record(self,obs,selected,snapshot):
        a=obs.actions[selected]; c=self.counts
        c[('action',a.kind,'selected')]+=1
        if obs.phase=='purchase':
            group=BOARD[obs.actions[0].primary].group
            c[('purchase',group,'opportunities')]+=1
            c[('purchase',group,'selected')]+=int(a.kind=='buy')
        if obs.phase=='jail':
            unowned=sum(snapshot.ownership[i]==0 for i in MDP_OWNABLE)
            stage='early (7+ unowned)' if unowned>=7 else 'late (0-6 unowned)'
            c[('jail',stage,'opportunities')]+=1
            c[('jail',stage,'selected')]+=int(a.kind!='jail_roll')
        if obs.phase=='trade_accept':
            c[('trade','accept','opportunities')]+=1; c[('trade','accept','selected')]+=int(a.kind=='accept')
        if obs.phase=='auction':
            group=BOARD[a.primary].group; c[('auction',group,'opportunities')]+=1
            c[('auction',group,'selected')]+=int(a.cash>0)
            c[('auction',group,'above_face')]+=int(a.cash>BOARD[a.primary].price)
            c[('auction',group,'bid_dollars')]+=a.cash
        if a.kind in ('build','scarcity_build','mortgage','unmortgage','sell_building','sell_group'):
            c[(a.kind,BOARD[a.primary].group,'selected')]+=1
    def rows(self):
        keys=sorted({(a,b) for a,b,_ in self.counts})
        return [(a,b,self.counts[a,b,'opportunities'],self.counts[a,b,'selected'],self.counts[a,b,'above_face'],self.counts[a,b,'bid_dollars']) for a,b in keys]


def evaluate_policy(agent,opponents,games,seed_block,max_rounds,root=None,label='evaluation',diagnostics=True,rotate_challenger=False):
    if not 0<games<=SEED_BLOCK: raise ValueError('Invalid evaluation count')
    rows=[]; diag=PolicyDiagnostics(); financial=Counter(); seed0=experiment_seed(seed_block); winner_counts=Counter()
    was_training=agent.online.training; agent.online.eval()
    try:
        with MonopolyEnv(opponents=opponents,max_rounds=max_rounds) as env:
            for ep in range(games):
                seat=ep%(len(opponents)+1)
                if rotate_challenger and len(opponents)==3 and opponents[0]!=RATIONAL:
                    # Balance all 12 ordered learner/challenger seat pairs.
                    challenger_seat=(seat+1+(ep//4)%3)%4
                    other_seats=[j for j in range(4) if j!=seat]
                    lineup=[RATIONAL]*3; lineup[other_seats.index(challenger_seat)]=opponents[0]
                    env.opponents=tuple(lineup)
                obs=env.reset(seed=seed0+ep,seat=seat); decisions=0
                while not env.done:
                    index=agent.select(obs,0.)
                    if diagnostics: diag.record(obs,index,env.get_state())
                    obs,_,_,_=env.step(index); decisions+=1
                info=env.last_info
                financial.update(info['financial_metrics'])
                winner_name=env.game.player_by_id(info['winner_id']).strategy.name if info['winner_id'] else 'Unresolved'
                winner_counts[winner_name]+=1
                rows.append((ep+1,info['seed'],info['seat'],int(info['won']),int(info['bankrupt']),int(info['unresolved']),info['rounds'],decisions,info['net_worth'],info['cash'],metric_total(info,'rent_received'),metric_total(info,'rent_paid'),winner_name,info['winner_id'] or 0))
                if root is not None and (ep+1)%max(1,DQN_EVAL_PROGRESS)==0: print(f'{label}: {ep+1}/{games} games',flush=True)
    finally: agent.online.train(was_training)
    wins=sum(r[3] for r in rows); rate=wins/games
    # Wilson interval, denominator all games, includes cutoff as non-win.
    z=1.96; den=1+z*z/games; center=(rate+z*z/(2*games))/den
    half=z*math.sqrt(rate*(1-rate)/games+z*z/(4*games*games))/den
    summary=dict(games=games,wins=wins,win_rate=rate,ci_low=max(0.,center-half),ci_high=min(1.,center+half),
        bankrupt=sum(r[4] for r in rows),unresolved=sum(r[5] for r in rows),mean_rounds=sum(r[6] for r in rows)/games,
        mean_net_worth=sum(r[8] for r in rows)/games,mean_rent_received=sum(r[10] for r in rows)/games,mean_rent_paid=sum(r[11] for r in rows)/games,seed_start=seed0,seed_end=seed0+games-1)
    summary.update({f'wins_{name}':winner_counts[name] for name in ('Learning Agent',*FOCAL,RATIONAL,'Unresolved')})
    if root is not None:
        csv_to(root,f'{label}_games.csv',('game','seed','seat','won','bankrupt','unresolved','rounds','decisions','net_worth','cash','rent_received','rent_paid','winner_strategy','winner_seat'),rows)
        csv_to(root,f'{label}_summary.csv',('metric','value'),list(summary.items())+[('opponents',' | '.join(opponents))])
        csv_to(root,f'{label}_actions.csv',('category','group','opportunities','selected','above_face','bid_dollars'),diag.rows())
        csv_to(root,f'{label}_financial.csv',('metric','group','total'),[(k,g,v) for (k,g),v in sorted(financial.items())])
        if SAVE_GRAPHS: plot_policy_diagnostics(root,label,diag)
    return summary


def plot_policy_diagnostics(root,label,diag):
    for category,groups,title in [('purchase',MDP_GROUP_NAMES,'Direct purchases / affordable purchase decisions'),
        ('jail',('early (7+ unowned)','late (0-6 unowned)'),'Voluntary jail release / jail decisions')]:
        rates=[diag.counts[category,g,'selected']/diag.counts[category,g,'opportunities'] if diag.counts[category,g,'opportunities'] else np.nan for g in groups]
        fig,ax=plt.subplots(figsize=(10,4)); x=np.arange(len(groups)); ax.bar(x,rates)
        ax.set_xticks(x,groups,rotation=35,ha='right'); ax.set_ylim(0,1.1); ax.set_ylabel('Fraction'); ax.set_title(title)
        for i,g in enumerate(groups):
            n=diag.counts[category,g,'opportunities']; ax.text(i,0 if not n else rates[i],f'n={n}',ha='center',va='bottom',fontsize=8)
        fig.tight_layout(); fig.savefig(root/f'{label}_{category}.png',dpi=150); plt.close(fig)


TRAIN_HEADER=('episode','seed','seat','won','bankrupt','unresolved','rounds','decisions','base_return','training_return','epsilon','updates','mean_loss','replay_size','net_worth','cash','rent_received','rent_paid')
VAL_HEADER=('episode','games','wins','win_rate','ci_low','ci_high','seed_start')


def plot_training(root,history,validation):
    episodes=np.array([r[0] for r in history]); wins=np.array([r[3] for r in history]); window=min(100,len(wins))
    rolling=np.convolve(wins,np.ones(window)/window,mode='valid')
    fig,ax=plt.subplots(figsize=(9,4)); ax.plot(episodes[window-1:],rolling,label=f'Training ({window}-game rolling mean)')
    if validation: ax.plot([r[0] for r in validation],[r[3] for r in validation],'o-',label='Fixed-seed validation (greedy)')
    ax.set(xlabel='Training games',ylabel='Win fraction',ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(root/'dqn_learning_curve.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); points=[(r[11],r[12]) for r in history if r[12] is not None]
    if points: ax.plot(*zip(*points))
    ax.set(xlabel='Optimizer updates',ylabel='Mean Huber loss per game'); fig.tight_layout(); fig.savefig(root/'dqn_loss.png',dpi=150); plt.close(fig)


def train_dqn(test=False):
    torch=require_torch(); device=neural_device(); root=neural_paths(test)
    games=DQN_TEST_GAMES if test else DQN_TRAIN_GAMES
    horizon=DQN_TEST_MAX_ROUNDS if test else MAX_ROUNDS
    batch=32 if test else DQN_BATCH_SIZE; warmup=64 if test else DQN_WARMUP
    target_interval=20 if test else DQN_TARGET_INTERVAL; n_step=DQN_N_STEP
    validation_games=4 if test else DQN_VALIDATION_GAMES
    interval=10 if test else DQN_VALIDATION_EVERY
    opponents=tuple(MDP_OPPONENTS); resume=DQN_RESUME and not test
    stop_at=games if test or DQN_STOP_AFTER is None else min(games,int(DQN_STOP_AFTER))
    if stop_at<1: raise ValueError("DQN_STOP_AFTER must be positive")
    if not (0<games<=SEED_BLOCK and 0<validation_games<=SEED_BLOCK and interval>0 and 0<batch<=warmup<=DQN_REPLAY_CAPACITY and DQN_UPDATE_EVERY>0 and target_interval>0 and 0<=MDP_GAMMA<=1 and DQN_CHECKPOINT_EVERY>0): raise ValueError('Invalid DQN training settings')
    if DQN_REWARD_MODE not in ('terminal','potential'): raise ValueError('Invalid reward mode')
    signature=dqn_signature(opponents,horizon,n_step,batch,warmup,target_interval,games)
    history=[]; validation=[]; replay=CompactReplay(DQN_REPLAY_CAPACITY); total_steps=0; best=-1.; best_weights=None; start=0
    seed0=training_seed() if not test else experiment_seed(DQN_TEST_SEED_BLOCK)
    clock=time.monotonic()
    print(f'DQN device={device}, reward={DQN_REWARD_MODE}, games={games}, opponents={opponents}, horizon={horizon}',flush=True)
    with MonopolyEnv(opponents=opponents,max_rounds=horizon) as env:
        obs=env.reset(seed=seed0,seat=0); agent=DQNAgent(obs.state.size,device,MODEL_SEED if not test else seed0)
        env.close()
        initial={k:v.detach().cpu().clone() for k,v in agent.online.state_dict().items()}
        if resume:
            record=read_checkpoint(root/'dqn_latest.pt')
            if record['signature']!=signature: raise ValueError('Resume settings differ from checkpoint; use original configuration or start fresh in a new directory')
            agent.online.load_state_dict(record['online']); agent.target.load_state_dict(record['target']); agent.optimizer.load_state_dict(record['optimizer'])
            agent.updates=record['updates']; agent.rng.setstate(record['rng']); agent.replay_rng.setstate(record['replay_rng']); torch.set_rng_state(record['torch_rng'])
            if device.type=='cuda' and record.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(record['cuda_rng'])
            history=record['history']; validation=record['validation']; start=record['episode']; total_steps=record['steps']; best=record['best']
            best_weights=record.get('best_weights')
            if best_weights is not None:
                # Roll back a best-model write that may have preceded an interrupted latest checkpoint.
                atomic_torch_save(dict(version=1,state_dim=agent.state_dim,action_dim=MDP_ACTION_FEATURES,
                    hidden=[list(x) for x in agent.hidden],online=best_weights,signature=signature),root/'dqn_best.pt')
            if record.get('replay') is not None: replay.restore(record['replay'])
            else: print('Resumed without replay: refilling buffer before further updates.',flush=True)
        if stop_at<start: raise ValueError("DQN_STOP_AFTER precedes saved checkpoint")
        for ep in range(start,stop_at):
            obs=env.reset(seed=seed0+ep,seat=ep%(len(opponents)+1)); acc=NStepAccumulator(n_step,MDP_GAMMA)
            epsilon=dqn_epsilon(ep,games); losses=[]; decisions=0; base_return=0.; shaped_return=0.; discount=1.
            phi=financial_potential(env.get_state(),env.done) if DQN_REWARD_MODE=='potential' else 0.
            packed=pack_actions(obs)
            while not env.done:
                i=agent.select(obs,epsilon); chosen=packed[i].copy(); state=obs.state
                nxt,base,done,info=env.step(i)
                next_phi=financial_potential(env.get_state(),done) if DQN_REWARD_MODE=='potential' else 0.
                reward=training_reward(base,phi,next_phi,MDP_GAMMA,DQN_REWARD_MODE)
                packed=pack_actions(nxt)
                for t in acc.push(ReplayTransition(state,chosen,reward,nxt.state,packed,done,MDP_GAMMA)): replay.add(t)
                base_return+=base; shaped_return+=discount*reward; discount*=MDP_GAMMA
                total_steps+=1; decisions+=1; obs=nxt; phi=next_phi
                if len(replay)>=warmup and total_steps%DQN_UPDATE_EVERY==0:
                    losses.append(agent.update(replay,batch,target_interval))
            info=env.last_info
            if not decisions: base_return=shaped_return=float(info['won'])
            assert not acc.pending and base_return==float(info['won'])
            history.append((ep+1,info['seed'],info['seat'],int(info['won']),int(info['bankrupt']),int(info['unresolved']),info['rounds'],decisions,base_return,shaped_return,epsilon,agent.updates,float(np.mean(losses)) if losses else None,len(replay),info['net_worth'],info['cash'],metric_total(info,'rent_received'),metric_total(info,'rent_paid')))
            if (ep+1)%interval==0 or ep+1==games:
                val=evaluate_policy(agent,opponents,validation_games,DQN_TEST_VAL_BLOCK if test else DQN_VALIDATION_SEED_BLOCK,horizon,diagnostics=False)
                validation.append((ep+1,val['games'],val['wins'],val['win_rate'],val['ci_low'],val['ci_high'],val['seed_start']))
                if val['win_rate']>best:
                    best=val['win_rate']; best_weights={k:v.detach().cpu().clone() for k,v in agent.online.state_dict().items()}
                    save_model(agent,root/'dqn_best.pt',signature)
                print(f'Validation at game {ep+1}: {val["wins"]}/{val["games"]} = {val["win_rate"]:.2%}; best={best:.2%}',flush=True)
            if (ep+1)%DQN_CHECKPOINT_EVERY==0 or ep+1==stop_at or (ep+1)%interval==0:
                save_model(agent,root/'dqn_final.pt',signature)
                atomic_torch_save(dict(version=1,signature=signature,state_dim=agent.state_dim,action_dim=MDP_ACTION_FEATURES,hidden=[list(x) for x in agent.hidden],
                    online=agent.online.state_dict(),target=agent.target.state_dict(),optimizer=agent.optimizer.state_dict(),updates=agent.updates,
                    rng=agent.rng.getstate(),replay_rng=agent.replay_rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
                    episode=ep+1,steps=total_steps,best=best,best_weights=best_weights,history=history,validation=validation,
                    replay=replay.export() if DQN_SAVE_REPLAY and not test else None),root/'dqn_latest.pt')
                csv_to(root,'dqn_training.csv',TRAIN_HEADER,history); csv_to(root,'dqn_validation.csv',VAL_HEADER,validation)
                if SAVE_GRAPHS and (ep+1==stop_at or (ep+1)%interval==0): plot_training(root,history,validation)
            if test or (ep+1)%DQN_PROGRESS_EVERY==0 or ep+1==games:
                elapsed=time.monotonic()-clock; rate=(ep+1-start)/max(elapsed,1e-9)
                print(f'Game {ep+1}/{games}: wins={sum(r[3] for r in history)}, epsilon={epsilon:.3f}, updates={agent.updates}, replay={len(replay)}, last_loss={history[-1][12]}, elapsed={elapsed/3600:.2f}h, rate={60*rate:.2f} games/min, estimated training remaining={(games-ep-1)/rate/3600:.2f}h (excluding final evaluation)',flush=True)
    # Recover derived files even if a prior job died just after saving its
    # final checkpoint but before writing its training CSVs or model export.
    if resume:
        save_model(agent,root/'dqn_final.pt',signature)
        csv_to(root,'dqn_training.csv',TRAIN_HEADER,history)
        csv_to(root,'dqn_validation.csv',VAL_HEADER,validation)
        if SAVE_GRAPHS and history: plot_training(root,history,validation)
    changed=any(not torch.equal(v.detach().cpu(),initial[k]) for k,v in agent.online.state_dict().items())
    summary=dict(model_seed=MODEL_SEED,elapsed_seconds_this_invocation=time.monotonic()-clock,device=str(device),parameters=sum(p.numel() for p in agent.online.parameters()),games=len(history),wins=sum(r[3] for r in history),updates=agent.updates,steps=total_steps,weights_changed=changed,replay_array_bytes_upper=replay.array_bytes(),reward_mode=DQN_REWARD_MODE,training_seed_start=seed0,validation_seed_start=experiment_seed(DQN_TEST_VAL_BLOCK if test else DQN_VALIDATION_SEED_BLOCK))
    csv_to(root,'dqn_training_summary.csv',('metric','value'),summary.items()); print(summary,flush=True)
    if test:
        assert agent.updates>0 and changed, 'Smoke test requires actual optimizer updates and changed weights'
        loaded,_=load_model(root/'dqn_final.pt',device)
        assert all(torch.equal(v,loaded.online.state_dict()[k]) for k,v in agent.online.state_dict().items())
        result=evaluate_policy(loaded,opponents,DQN_TEST_EVAL_GAMES,DQN_TEST_EVAL_BLOCK,horizon,root,'dqn_test_evaluation')
        print('Held-out smoke evaluation:',result,flush=True)
    return summary


def run_dqn_evaluation():
    global DIEHARD_COLORS
    device=neural_device(); root=neural_paths(); agent,signature=load_model(root/DQN_EVALUATION_MODEL,device)
    import hashlib
    if signature.get("data_sha256")!=hashlib.sha256(DATA_FILE.read_bytes()).hexdigest() or signature.get("action_kinds")!=list(ACTION_KINDS) or signature.get("phases")!=list(DECISION_PHASES):
        raise ValueError("Model and current dataset/encoding differ")
    DIEHARD_COLORS=tuple(signature.get("diehard",DIEHARD_COLORS))
    if signature.get("max_rounds")!=MAX_ROUNDS:
        print("Warning: evaluation horizon differs from training horizon.",flush=True)
    # Use independent held-out blocks per matchup; validation seeds never reused.
    for i,opponents in enumerate(DQN_EVAL_LINEUPS):
        label=f'dqn_evaluation_{i+1}'
        result=evaluate_policy(agent,tuple(opponents),DQN_EVAL_GAMES,DQN_EVAL_SEED_BLOCK+i,MAX_ROUNDS,root,label,rotate_challenger=True)
        print(label,opponents,result,flush=True)


def run_dqn_tests():
    import unittest
    torch=require_torch(); device=neural_device('cpu')
    class NeuralTests(unittest.TestCase):
        def test_pack_round_trip(self):
            with MonopolyEnv(max_rounds=10) as env:
                obs=env.reset(seed=42)
                for _ in range(30):
                    np.testing.assert_allclose(unpack_actions(pack_actions(obs)),obs.action_features[:len(obs.actions)],atol=1e-7)
                    if env.done: break
                    obs,*_=env.step(0)
        def test_potential_telescopes(self):
            potentials=[.025,.04,.09,0.]; base=[0.,0.,1.]
            for gamma in (1.,.9):
                shaped=sum(gamma**i*training_reward(r,potentials[i],potentials[i+1],gamma,'potential') for i,r in enumerate(base))
                self.assertAlmostEqual(shaped,sum(gamma**i*r for i,r in enumerate(base))-potentials[0])
        def test_n_step_terminal_flush(self):
            a=NStepAccumulator(3,.9); s=np.zeros(2,np.float32); action=np.zeros(5,np.int16); menu=np.zeros((1,5),np.int16)
            def t(r,d): return ReplayTransition(s,action,r,s,menu[:0] if d else menu,d,.9)
            self.assertEqual(a.push(t(0,False)),[]); self.assertEqual(a.push(t(0,False)),[])
            out=a.push(t(1,True)); self.assertEqual(len(out),3); self.assertFalse(a.pending)
            np.testing.assert_allclose([x.reward for x in out],[.81,.9,1]); self.assertTrue(all(x.done for x in out))
        def test_double_target_mask(self):
            class Scores(torch.nn.Module):
                def __init__(self,offset): super().__init__(); self.offset=offset
                def forward(self,s,a): return a[:,:,self.offset]
            a=torch.tensor([[[.4,.2],[.3,.8],[99.,99.]],[[0.,0.],[0.,0.],[0.,0.]]]); s=torch.zeros(2,1)
            y=double_dqn_targets(Scores(0),Scores(1),s,a,torch.tensor([[True,True,False],[False,False,False]]),torch.tensor([0.,1.]),torch.ones(2),torch.tensor([False,True]))
            torch.testing.assert_close(y,torch.tensor([.2,1.]))
        def test_replay_ring_and_update(self):
            r=CompactReplay(4); agent=DQNAgent(960,device,123)
            s=np.zeros(960,np.float32); action=np.zeros(5,np.int16); menu=np.empty((0,5),np.int16)
            for _ in range(6): r.add(ReplayTransition(s,action,1.,s,menu,True,1.))
            self.assertEqual(len(r),4); before=[p.detach().clone() for p in agent.online.parameters()]
            loss=agent.update(r,4,1); self.assertTrue(math.isfinite(loss)); self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,agent.online.parameters())))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(agent.online.parameters(),agent.target.parameters())))
            other=CompactReplay(4); other.restore(r.export()); self.assertEqual(len(other),4); self.assertEqual(other.cursor,r.cursor)
        def test_checkpoint_roundtrip(self):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'model.pt'; agent=DQNAgent(960,device,123); save_model(agent,p,{})
                loaded,_=load_model(p,device)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(agent.online.parameters(),loaded.online.parameters())))
        def test_seed_blocks(self):
            blocks=[DQN_TRAIN_SEED_BLOCK,DQN_VALIDATION_SEED_BLOCK,DQN_TEST_SEED_BLOCK,DQN_TEST_VAL_BLOCK,DQN_TEST_EVAL_BLOCK]+list(range(DQN_EVAL_SEED_BLOCK,DQN_EVAL_SEED_BLOCK+len(DQN_EVAL_LINEUPS)))
            self.assertEqual(len(blocks),len(set(blocks))); self.assertTrue(all(x>MDP_SEED_BLOCK for x in blocks))
    return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NeuralTests)).wasSuccessful()


# PROJECT ENTRY POINT

def figures_dir():
    path = project_root() / FIGURES_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def legacy_main(mode):
    global DIEHARD_COLORS, NUM_REPLICATES, GAMES_PER_COLOR, GAMES_PER_EXPERIMENT
    global MOVEMENT_ROLLS, MAX_ROUNDS, OUTPUT_DIR, FIGURES_DIR, SHOW_PROGRESS_EVERY
    if mode == "neural-tests":
        raise SystemExit(0 if run_dqn_tests() else 1)
    if mode == "train-test":
        train_dqn(test=True)
        return
    if mode == "train":
        train_dqn()
        return
    if mode == "evaluate":
        run_dqn_evaluation()
        return
    if mode == "rule-tests":
        raise SystemExit(0 if run_rule_tests() else 1)
    if mode == "mdp-test":
        OUTPUT_DIR, FIGURES_DIR = "phase4_mdp_test_results", "phase4_mdp_test_figures"
        run_mdp_smoke_test()
        return
    if mode == "quick-test":
        NUM_REPLICATES = GAMES_PER_EXPERIMENT = 8
        GAMES_PER_COLOR = 4
        MOVEMENT_ROLLS = 1000 * MOVEMENT_BATCHES
        MAX_ROUNDS = 100
        OUTPUT_DIR, FIGURES_DIR = "phase4_quick_test_results", "phase4_quick_test_figures"
        SHOW_PROGRESS_EVERY = 0
    if mode == "charts-only":
        run_strategy_experiments(redraw_only=True)
        return
    if RUN_FULL_SIMULATION and NUM_PLAYERS != len(STRATEGY_LINEUP):
        raise ValueError("NUM_PLAYERS must match STRATEGY_LINEUP length")
    if AUTO_SELECT_DIEHARD_COLOR and not RUN_DIEHARD_SWEEP:
        raise ValueError("Automatic color selection requires RUN_DIEHARD_SWEEP")
    # Sweep first so optional selection applies consistently to all subsequent games.
    if RUN_DIEHARD_SWEEP:
        best = run_diehard_sweep()
        print(f"Best observed Diehard color: {best}")
        if AUTO_SELECT_DIEHARD_COLOR:
            DIEHARD_COLORS = (best,)
    baseline = run_replicates() if RUN_FULL_SIMULATION else None
    if RUN_MOVEMENT_CHECK:
        simulate_movement()
    chain = analyze_markov_chain() if RUN_MARKOV_CHAIN else None
    if RUN_MODEL_VALIDATION:
        required = [LANDING_FILE, MOVEMENT_FILE, MOVEMENT_BATCH_FILE, RENT_FILE]
        missing = [name for name in required if not (output_dir() / name).exists()]
        if missing:
            raise FileNotFoundError("Validation requires these simulation CSVs: " + ", ".join(missing))
        if not (RUN_FULL_SIMULATION and RUN_MOVEMENT_CHECK and SAVE_RESULTS_CSV):
            print("Validation may reuse existing CSVs; ensure their settings match this run.")
        compare_results(chain)
    if RUN_LITERATURE_COMPARISON:
        compare_literature(chain if chain is not None else analyze_markov_chain())
    if RUN_STRATEGY_EXPERIMENTS:
        # Reuse experiment 1 only when its lineup and sample size match exactly.
        reusable = baseline if (baseline is not None and STRATEGY_LINEUP == FOCAL
                                and NUM_REPLICATES == GAMES_PER_EXPERIMENT) else None
        run_strategy_experiments(baseline=reusable)
    if RUN_MDP_SMOKE_TEST:
        run_mdp_smoke_test(n_games=4 if mode=="quick-test" else None, max_rounds=60 if mode=="quick-test" else None)

    if RUN_DQN_TRAINING and mode != "benchmark":
        train_dqn(test=mode=="quick-test")


# =====================================================================
# PHASES 5/6: INDEPENDENT CRC RUNS, HELD-OUT COMPARISON, FINAL REPORT DATA
# =====================================================================

def project_root():
    return Path(RUN_ROOT or ROOT_OVERRIDE or LOCAL_ROOT).expanduser().resolve()


def training_seed(seed=None):
    seed=MODEL_SEED if seed is None else int(seed)
    if not 42<=seed<=10000: raise ValueError('Model seed must be between 42 and 10000')
    return TRAIN_SEED_BASE+(seed-42)*SEED_BLOCK


def benchmark_root():
    return Path(BENCHMARK_ROOT).expanduser().resolve() if BENCHMARK_ROOT else project_root().parent/'benchmark_output'


def read_csv_at(path):
    with Path(path).open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def write_json(path,obj):
    path=Path(path); temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf-8'); temp.replace(path)


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


def engine_signature():
    # Match the actual gameplay rules, not neural training hyperparameters.
    keys=('max_rounds','data_sha256','action_kinds','phases','max_actions','management_limit','trade_candidates',
          'auction_fractions','auctions','trading','trade_every','purchase_reserve','development_reserve',
          'jail_fraction','trade_group_bonus','trade_near_bonus','trade_increment','trade_max','max_builds',
          'auction_open','starting_cash','go_salary','jail_fine')
    sig=dqn_signature(MDP_OPPONENTS,MAX_ROUNDS,DQN_N_STEP,DQN_BATCH_SIZE,DQN_WARMUP,DQN_TARGET_INTERVAL,DQN_TRAIN_GAMES)
    source=Path(__file__).read_text(encoding='utf-8')
    # Hash game/strategy implementation and state encoding independently of the
    # central settings so modifying training length need not rerun benchmarks.
    game=source[source.index('# BOARD '):source.index('# MULTIPLE-GAME SIMULATION')]
    mdp=source[source.index('class PlayerState:'):source.index('def run_mdp_smoke_test(')]
    return {**{k:sig[k] for k in keys},'engine_sha256':hashlib.sha256((game+mdp).encode()).hexdigest()}


def completion(root,mode):
    path=Path(root)/'COMPLETED.json'
    if not path.is_file(): raise RuntimeError(f'{mode} has not completed successfully: {path}')
    obj=json.loads(path.read_text())
    if obj.get('mode')!=mode or obj.get('engine')!=engine_signature():
        raise ValueError(f'Incompatible {mode} manifest at {path}; check dataset, rules and horizon')
    for rel,digest in obj['files'].items():
        p=Path(root)/rel
        if not p.is_file() or file_hash(p)!=digest: raise ValueError(f'Missing or altered completed output: {p}')
    return obj


def finish_manifest(mode,paths,**metadata):
    root=project_root()
    files={str(Path(p).relative_to(root)):file_hash(p) for p in paths}
    obj=dict(mode=mode,engine=engine_signature(),source_sha256=file_hash(__file__),files=files,**metadata)
    write_json(root/'COMPLETED.json',obj)
    print(f'SUCCESS: {mode} complete: {root / "COMPLETED.json"}',flush=True)
    return obj


@contextmanager
def run_lock(root):
    # CRC/Linux advisory lock, released automatically even if the process dies.
    # On Windows use msvcrt for local execution.
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            if f.tell()==0: f.write(b'0'); f.flush()
            f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            try: fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as e: raise RuntimeError(f'Output folder already in use: {root}') from e
        yield


def wilson(w,n):
    p=w/n; z=1.96; d=1+z*z/n; c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,c-h),min(1.,c+h)


def benchmark_mode():
    if not all((RUN_FULL_SIMULATION,RUN_MARKOV_CHAIN,RUN_DIEHARD_SWEEP,RUN_STRATEGY_EXPERIMENTS,RUN_MODEL_VALIDATION,RUN_MOVEMENT_CHECK,RUN_LITERATURE_COMPARISON,SAVE_RESULTS_CSV)):
        raise ValueError('benchmark requires all original benchmark/validation switches enabled')
    if NUM_REPLICATES!=GAMES_PER_EXPERIMENT or STRATEGY_LINEUP!=FOCAL or not AUTO_SELECT_DIEHARD_COLOR or not ROTATE_TURN_ORDER:
        raise ValueError('benchmark expects the original four-player lineup, color selection and seat rotation')
    start=time.monotonic(); legacy_main('benchmark')
    # A single designated Reserve Bot seat in an all-Reserve game, not all four wins.
    reserve=run_replicates([RATIONAL]*4,GAMES_PER_EXPERIMENT,experiment_seed(RESERVE_BASELINE_SEED_BLOCK),save_csv=False,allow_log=False,label='(Reserve mirror)')
    wins=sum(r['winner_seat']==((-(r['replicate']-1))%4+1) for r in reserve['results'])
    unresolved=GAMES_PER_EXPERIMENT-sum(reserve['wins'].values())
    rows=[]
    for r in read('experiments_summary.csv'):
        if r['strategy'] in FOCAL and not r['experiment'].startswith('1:'):
            n=int(r['games']); w=int(r['wins']); lo,hi=wilson(w,n)
            rows.append((r['strategy'],n,w,w/n,lo,hi,float(r['unfinished_pct'])/100,float(r['avg_game_length_rounds'])))
    n=GAMES_PER_EXPERIMENT; lo,hi=wilson(wins,n)
    rows.append((RATIONAL,n,wins,wins/n,lo,hi,unresolved/n,reserve['avg_len']))
    csv_to(output_dir(),'common_opponents_baseline.csv',('strategy','games','wins','win_rate','ci_low','ci_high','unresolved_rate','mean_rounds'),rows)
    print('\nCOMMON OPPONENTS BENCHMARK (one focal player vs three Reserve Bots)')
    for name,n,w,r,lo,hi,u,rounds in rows: print(f'{name:18} {w:6}/{n:<6} {r:7.2%} (95% CI {lo:.2%} to {hi:.2%}) unresolved={u:.2%}')
    finish_manifest('benchmark',[p for p in output_dir().glob('*') if p.is_file()],diehard_colors=list(DIEHARD_COLORS),benchmark_seed=RANDOM_SEED,
                    games_per_color=GAMES_PER_COLOR,games_per_experiment=GAMES_PER_EXPERIMENT,elapsed_seconds=time.monotonic()-start)


def load_benchmark():
    global DIEHARD_COLORS
    root=benchmark_root(); obj=completion(root,'benchmark')
    if obj['benchmark_seed']!=RANDOM_SEED: raise ValueError('Benchmark base seed mismatch')
    DIEHARD_COLORS=tuple(obj['diehard_colors'])
    print(f'Loaded read-only benchmark: {root}; Diehard={DIEHARD_COLORS}',flush=True)
    return obj,read_csv_at(root/'results'/'common_opponents_baseline.csv')


def study_lineups():
    return [(i,tuple(o)) for i,o in enumerate(DQN_EVAL_LINEUPS)
            if (i==0 and RESEARCH_COMMON_MATCHUP) or (i!=0 and RESEARCH_DIRECT_MATCHUPS)]


def print_comparison(rows,base):
    print('\nCOMMON OPPONENTS: focal player vs three Reserve Bots (all games denominator)')
    for r in base: print(f"{r['strategy']:18} {int(r['wins']):6}/{int(r['games']):<6} {float(r['win_rate']):7.2%}")
    common=next((r for r in rows if r['matchup']=='Reserve Bot'),None)
    if common: print(f"{'Neural Network':18} {common['wins']:6}/{common['games']:<6} {common['win_rate']:7.2%} (95% Wilson {common['ci_low']:.2%} to {common['ci_high']:.2%})")
    print('\nDIRECT COMPETITION: network + named opponent + two Reserve Bots')
    for r in rows:
        if r['matchup']==RATIONAL: continue
        print(f"{r['matchup']:18} NN={r['win_rate']:7.2%} opponent={r['challenger_win_rate']:7.2%} other Reserve Bots={r['reserve_win_rate']:7.2%} unresolved={r['unresolved_rate']:7.2%}")


def research_mode():
    if not study_lineups(): raise ValueError('Enable at least one evaluation matchup')
    if DQN_EVAL_LINEUPS[0]!=(RATIONAL,)*3 or any(len(o)!=3 or o[0] not in FOCAL or tuple(o[1:])!=(RATIONAL,RATIONAL) for o in DQN_EVAL_LINEUPS[1:]) or len(set(o[0] for o in DQN_EVAL_LINEUPS))!=len(DQN_EVAL_LINEUPS):
        raise ValueError('Research lineups must be common Reserve Bots, then distinct named challengers with two Reserve Bots')
    if not ROTATE_TURN_ORDER or not 0<DQN_EVAL_GAMES<=SEED_BLOCK: raise ValueError('Use rotating seats and valid evaluation size')
    start=time.monotonic(); benchmark,base=load_benchmark(); root=neural_paths()
    if not DQN_RESUME and any(root.glob('dqn_*.pt')):
        raise FileExistsError('Existing model files: choose a new output folder or explicitly resume')
    training=train_dqn()
    if training['games']!=DQN_TRAIN_GAMES:
        print('Intentional partial training: no final evaluation or completion marker.',flush=True); return
    agent,sig=load_model(root/DQN_EVALUATION_MODEL,neural_device())
    if sig!=dqn_signature(MDP_OPPONENTS,MAX_ROUNDS,DQN_N_STEP,DQN_BATCH_SIZE,DQN_WARMUP,DQN_TARGET_INTERVAL,DQN_TRAIN_GAMES):
        raise ValueError('Selected checkpoint does not match this training configuration')
    rows=[]; paths=[]
    for i,opponents in study_lineups():
        label=f'dqn_evaluation_{i+1}'; name=opponents[0]
        r=evaluate_policy(agent,opponents,DQN_EVAL_GAMES,DQN_EVAL_SEED_BLOCK+i,MAX_ROUNDS,root,label,rotate_challenger=True)
        n=r['games']; rows.append(dict(matchup=name,label=label,**r,challenger_win_rate=r.get(f'wins_{name}',0)/n if i else 0.,reserve_win_rate=r['wins_Reserve Bot']/n,unresolved_rate=r['unresolved']/n))
        paths.extend(root/f'{label}_{suffix}.csv' for suffix in ('games','summary','actions','financial'))
        print(f"{name}: network {r['wins']}/{n} = {r['win_rate']:.2%}; 95% Wilson [{r['ci_low']:.2%}, {r['ci_high']:.2%}]",flush=True)
    csv_to(root,'final_matchups.csv',list(rows[0]),[list(r.values()) for r in rows]); print_comparison(rows,base)
    vals=read_csv_at(root/'dqn_validation.csv'); best=max(vals,key=lambda r:float(r['win_rate']))
    print(f"\nTraining: {training['games']} games, {training['wins']} wins, {training['updates']} updates; best validation {float(best['win_rate']):.2%} at game {best['episode']}; elapsed this job {(time.monotonic()-start)/3600:.2f} h",flush=True)
    common=next((r for r in rows if r['matchup']==RATIONAL),None)
    if common:
        a=read_csv_at(root/f"{common['label']}_actions.csv")
        print('LEARNED STRATEGY (held-out games against three Reserve Bots)')
        for r in a:
            if r['category'] in ('purchase','jail','trade') and int(r['opportunities']):
                print(f"  {r['category']} / {r['group']}: {int(r['selected'])}/{int(r['opportunities'])} ({int(r['selected'])/int(r['opportunities']):.2%})")
        f=read_csv_at(root/f"{common['label']}_financial.csv")
        for group in MDP_GROUP_NAMES:
            metrics={r['metric']:float(r['total']) for r in f if r['group']==group}
            print(f"  {group}: mean rent received ${metrics.get('rent_received',0)/common['games']:.2f}; mean builds {sum(metrics.get('built_level_'+str(k),0) for k in range(1,6))/common['games']:.3f}")
    paths.extend(root/n for n in ('final_matchups.csv','dqn_training.csv','dqn_training_summary.csv','dqn_validation.csv',DQN_EVALUATION_MODEL,'dqn_latest.pt'))
    finish_manifest('research',paths,model_seed=MODEL_SEED,train_seed_start=training_seed(),train_seed_end=training_seed()+DQN_TRAIN_GAMES-1,
        training_signature=sig,diehard_colors=list(DIEHARD_COLORS),benchmark_sha256=file_hash(benchmark_root()/'COMPLETED.json'),
        evaluation_model=DQN_EVALUATION_MODEL,eval_games=DQN_EVAL_GAMES,lineups=[list(o) for _,o in study_lineups()],eval_seed_block=DQN_EVAL_SEED_BLOCK,
        elapsed_seconds_this_invocation=time.monotonic()-start)


def aggregate_mode():
    bench,base=load_benchmark(); root=project_root(); out=output_dir(); figdir=figures_dir()
    roots=[Path(p).expanduser().resolve() for p in AGGREGATE_ROOTS.split(os.pathsep)] if AGGREGATE_ROOTS else [root.parent/f'model_output_{i}' for i in range(1,len(MODEL_SEEDS)+1)]
    if len(roots)!=len(MODEL_SEEDS) or len(set(roots))!=len(roots): raise ValueError('Specify one distinct folder per expected model seed')
    manifests=[completion(p,'research') for p in roots]
    if set(m['model_seed'] for m in manifests)!=set(MODEL_SEEDS): raise ValueError('Missing or duplicated model seeds')
    compare_keys=('source_sha256','diehard_colors','benchmark_sha256','evaluation_model','eval_games','lineups','eval_seed_block')
    for m in manifests:
        if m['benchmark_sha256']!=file_hash(benchmark_root()/'COMPLETED.json'): raise ValueError('Run used a different benchmark')
        if any(m[k]!=manifests[0][k] for k in compare_keys): raise ValueError('Incompatible evaluation configurations')
        sig=lambda x:{k:v for k,v in x['training_signature'].items() if k not in ('seed','training_seed_start')}
        if sig(m)!=sig(manifests[0]): raise ValueError('Different training hyperparameters; aggregate separately')
    ranges=sorted((m['train_seed_start'],m['train_seed_end']) for m in manifests)
    if any(a[1]>=b[0] for a,b in zip(ranges,ranges[1:])): raise ValueError('Overlapping training seed blocks')
    allrows=[]; by_match={}; acts=Counter(); finance=Counter(); validation=[]; run_info=[]
    for path,m in sorted(zip(roots,manifests),key=lambda pair:pair[1]['model_seed']):
        seed=m['model_seed']; d=path/'neural'; rr=read_csv_at(d/'final_matchups.csv'); val=read_csv_at(d/'dqn_validation.csv')
        train=read_csv_at(d/'dqn_training.csv'); expected=m['training_signature']['planned_games']
        if len(train)!=expected or [int(r['seed']) for r in train]!=list(range(m['train_seed_start'],m['train_seed_end']+1)): raise ValueError('Training records incomplete or wrong seeds')
        if len(rr)!=len(m['lineups']): raise ValueError('Missing matchups')
        for r in rr:
            label=r['label']; games=read_csv_at(d/f'{label}_games.csv'); n=int(r['games'])
            seeds=tuple(int(g['seed']) for g in games); outcomes=np.array([int(g['won']) for g in games],dtype=float)
            expected_start=experiment_seed(m['eval_seed_block']+int(label.rsplit('_',1)[1])-1)
            if n!=m['eval_games'] or len(games)!=n or sum(outcomes)!=int(r['wins']) or seeds!=tuple(range(expected_start,expected_start+n)): raise ValueError('Invalid evaluation records')
            key=r['matchup']; previous=by_match.setdefault(key,[])
            if previous and previous[0][1]!=seeds: raise ValueError('Evaluation seeds differ between models')
            previous.append((seed,seeds,outcomes,r)); allrows.append((seed,key,n,int(r['wins']),float(r['win_rate']),float(r['ci_low']),float(r['ci_high']),float(r['challenger_win_rate']),float(r['reserve_win_rate']),float(r['unresolved_rate'])))
            for a in read_csv_at(d/f'{label}_actions.csv'):
                for k in ('opportunities','selected','above_face','bid_dollars'): acts[key,a['category'],a['group'],k]+=int(a[k])
            for f in read_csv_at(d/f'{label}_financial.csv'): finance[key,f['metric'],f['group']]+=float(f['total'])
        validation.extend((seed,int(r['episode']),float(r['win_rate'])) for r in val)
        best=max(val,key=lambda r:float(r['win_rate'])); run_info.append((seed,expected,sum(int(r['won']) for r in train),int(best['episode']),float(best['win_rate']),str(path)))
    csv_to(out,'individual_models.csv',('model_seed','matchup','games','wins','win_rate','wilson_low','wilson_high','challenger_win_rate','reserve_win_rate','unresolved_rate'),allrows)
    csv_to(out,'training_models.csv',('model_seed','training_games','training_wins','best_validation_episode','best_validation_rate','output_path'),run_info)
    csv_to(out,'validation_curves.csv',('model_seed','episode','win_rate'),validation)
    stats=[]
    for name,entries in by_match.items():
        rates=np.array([e[2].mean() for e in entries]); n=len(entries); n_games=len(entries[0][1]); seed_means=np.stack([e[2] for e in entries]).mean(axis=0)
        # SD across trained policies, not an IID pooled binomial CI. Conditional
        # seed-cluster SE averages paired outcomes first; ignores training uncertainty.
        se=float(seed_means.std(ddof=1)/math.sqrt(n_games)) if n_games>1 else float('nan')
        stats.append((name,n,n_games,float(rates.mean()),float(rates.std(ddof=1)) if n>1 else 0.,float(rates.min()),float(rates.max()),se,
                      float(np.mean([float(e[3]['challenger_win_rate']) for e in entries])),float(np.mean([float(e[3]['reserve_win_rate']) for e in entries])),float(np.mean([float(e[3]['unresolved_rate']) for e in entries]))))
    csv_to(out,'model_comparison.csv',('matchup','models','games_per_model','mean_win_rate','sd_across_models','min_win_rate','max_win_rate','conditional_seed_cluster_se','mean_challenger_win_rate','mean_reserve_win_rate','mean_unresolved_rate'),stats)
    csv_to(out,'combined_actions.csv',('matchup','category','group','opportunities','selected','selected_per_opportunity','above_face','bid_dollars'),[(m,c,g,acts[m,c,g,'opportunities'],acts[m,c,g,'selected'],acts[m,c,g,'selected']/acts[m,c,g,'opportunities'] if acts[m,c,g,'opportunities'] else '',acts[m,c,g,'above_face'],acts[m,c,g,'bid_dollars']) for m,c,g in sorted({k[:3] for k in acts})])
    csv_to(out,'combined_financial.csv',('matchup','metric','group','total','mean_per_game'),[(m,k,g,v,v/(len(by_match[m])*len(by_match[m][0][1]))) for (m,k,g),v in sorted(finance.items())])
    common=next((r for r in stats if r[0]==RATIONAL),None)
    comparison=[(r['strategy'],float(r['win_rate']),float(r['ci_low']),float(r['ci_high']),'Wilson 95% CI, fixed strategy') for r in base]
    if common: comparison.append(('Neural Network',common[3],max(0,common[3]-common[4]),min(1,common[3]+common[4]),'mean +/- 1 SD across models (clipped to [0,1])'))
    csv_to(out,'strategy_comparison.csv',('strategy','win_rate','lower','upper','uncertainty_type'),comparison)
    lines=['FINAL COMBINED RESULTS','Common opponents: one focal player vs three Reserve Bots']
    for name,rate,lo,hi,kind in comparison: lines.append(f'{name:18} {rate:7.2%} [{lo:.2%}, {hi:.2%}] {kind}')
    lines.append('\nDirect matchups and common-opponent evaluation: mean +/- between-model SD')
    for r in stats: lines.append(f'{r[0]:18} NN={r[3]:.2%} +/- {r[4]:.2%}; challenger={r[8]:.2%}; Reserve aggregate={r[9]:.2%}; unresolved={r[10]:.2%}')
    lines.append('Shared evaluation seeds: between-model SD is descriptive; conditional seed-cluster SE is not total training uncertainty. No pooled IID interval.')
    lines.append('All models included; best checkpoints selected on validation only. Purchase rates conditional on affordable opportunities, not causal preferences.')
    if common:
        for group in MDP_GROUP_NAMES:
            n=acts[RATIONAL,'purchase',group,'opportunities']; k=acts[RATIONAL,'purchase',group,'selected']
            lines.append(f'{group} direct purchase: {k}/{n} ({k/n:.2%})' if n else f'{group} direct purchase: no opportunities')
        for stage in ('early (7+ unowned)','late (0-6 unowned)'):
            n=acts[RATIONAL,'jail',stage,'opportunities']; k=acts[RATIONAL,'jail',stage,'selected']
            lines.append(f'Jail {stage}: {k}/{n} voluntary releases ({k/n:.2%})' if n else f'Jail {stage}: no opportunities')
        theory=read_csv_at(benchmark_root()/'results'/'income_14_3_groups.csv')
        literature=read_csv_at(benchmark_root()/'results'/'literature_strategy_reference.csv')
        rank={r['property_group']:int(r['rank']) for r in literature}; group_rows=[]
        for r in theory:
            if r['level'] not in ('3 houses each','all 4 owned','both owned'): continue
            g=r['group']; n=acts[RATIONAL,'purchase',g,'opportunities']; k=acts[RATIONAL,'purchase',g,'selected']
            group_rows.append((g,r['level'],float(r['return_pct_per_round']),rank[g],n,k,k/n if n else '',finance[RATIONAL,'rent_received',g]/(common[1]*common[2])))
        csv_to(out,'theory_vs_learned.csv',('group','theoretical_level','gross_roi_pct_per_round','eithun_two_player_rank','affordable_opportunities','direct_purchases','direct_purchase_rate','mean_realized_rent_per_game'),group_rows)
    (out/'final_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('\n'.join(lines),flush=True)
    if SAVE_GRAPHS:
        fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(comparison)); rates=[r[1]*100 for r in comparison]; errs=[[max(0,(r[1]-r[2])*100) for r in comparison],[max(0,(r[3]-r[1])*100) for r in comparison]]
        ax.bar(x,rates,yerr=errs,capsize=4,color=[BLUE if r[0]=='Neural Network' else MUTED for r in comparison]); ax.set_xticks(x,[r[0] for r in comparison],rotation=25,ha='right'); ax.set_ylabel('Win rate (%)'); ax.set_title('Common opponents: fixed Wilson CI / network between-model SD'); ax.axhline(25,ls='--',color=INK2); fig.tight_layout(); fig.savefig(figdir/'strategy_comparison.png'); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(stats)); ax.bar(x,[100*r[3] for r in stats],yerr=[100*r[4] for r in stats],capsize=4,color=BLUE,label='Neural network mean ± SD'); ax.scatter(x,[100*r[8] if r[0]!=RATIONAL else np.nan for r in stats],color=ORANGE,label='Named challenger mean',zorder=3); ax.set_xticks(x,[r[0] for r in stats],rotation=25,ha='right'); ax.set_ylabel('Win rate (%)'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'direct_matchups.png'); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5));
        for seed in MODEL_SEEDS:
            points=[(e,v) for s,e,v in validation if s==seed]; ax.plot(*zip(*points),label=str(seed))
        ax.set(xlabel='Training games',ylabel='Validation win fraction',ylim=(0,1)); ax.legend(title='Model seed'); fig.tight_layout(); fig.savefig(figdir/'validation_curves.png'); plt.close(fig)
        if common:
            for cat,groups in [('purchase',MDP_GROUP_NAMES),('jail',('early (7+ unowned)','late (0-6 unowned)'))]:
                vals=[acts[RATIONAL,cat,g,'selected']/acts[RATIONAL,cat,g,'opportunities'] if acts[RATIONAL,cat,g,'opportunities'] else np.nan for g in groups]
                fig,ax=plt.subplots(figsize=(9,4)); ax.bar(groups,vals,color=BLUE); ax.set(ylim=(0,1),ylabel='Selected / opportunities',title=f'Combined {cat} decisions against three Reserve Bots'); ax.tick_params(axis='x',rotation=25); fig.tight_layout(); fig.savefig(figdir/f'combined_{cat}.png'); plt.close(fig)
        if common:
            fig,ax=plt.subplots(figsize=(8,5))
            for g,level,roi,rank_value,n,k,rate,rent in group_rows:
                if n:
                    ax.scatter(roi,100*rate,color=BLUE); ax.annotate(g,(roi,100*rate),xytext=(4,4),textcoords='offset points',fontsize=8)
            ax.set(xlabel='Theoretical gross return per round (%) at stated development level',ylabel='Direct purchase rate (%)',title='Theoretical returns versus learned purchase behavior'); grid(ax,'both'); fig.tight_layout(); fig.savefig(figdir/'theory_vs_learned.png'); plt.close(fig)
    finish_manifest('aggregate',[p for p in out.glob('*') if p.is_file()],model_seeds=list(MODEL_SEEDS),benchmark_sha256=file_hash(benchmark_root()/'COMPLETED.json'))


def main():
    global RUN_ROOT,DQN_RESUME
    modes=(*FINAL_MODES,'full','quick-test','rule-tests','charts-only','mdp-test','train','evaluate','train-test','neural-tests')
    selected=[a[2:] for a in sys.argv[1:] if a.startswith('--') and a[2:] in modes]
    if len(selected)>1: raise ValueError('Choose only one execution mode')
    mode=selected[0] if selected else os.environ.get('MONOPOLY_MODE',RUN_MODE)
    if mode not in modes: raise ValueError(f'Unknown run mode: {mode}')
    if os.environ.get('MONOPOLY_RESUME')=='1': DQN_RESUME=True
    if ROOT_OVERRIDE: RUN_ROOT=Path(ROOT_OVERRIDE)
    elif mode=='benchmark': RUN_ROOT=LOCAL_ROOT/'benchmark_output'
    elif mode=='research': RUN_ROOT=LOCAL_ROOT/f'model_output_{MODEL_SEED-41}'
    elif mode=='aggregate': RUN_ROOT=LOCAL_ROOT/'combined_results'
    else: RUN_ROOT=LOCAL_ROOT/f'local_{mode}'
    print(f'Mode={mode}, output={project_root()}, model seed={MODEL_SEED}',flush=True)
    if mode in FINAL_MODES:
        with run_lock(project_root()):
            if (project_root()/'COMPLETED.json').exists(): raise FileExistsError('This output folder has a completion marker; use a new folder to avoid overwriting completed results.')
            if mode=='benchmark': benchmark_mode()
            elif mode=='research': research_mode()
            else: aggregate_mode()
    else:
        if (project_root()/'COMPLETED.json').exists() and mode not in ('rule-tests','neural-tests'):
            raise FileExistsError('Use a separate output folder for legacy/test modes; completed research outputs are immutable.')
        legacy_main(mode)


if __name__=='__main__': main()
