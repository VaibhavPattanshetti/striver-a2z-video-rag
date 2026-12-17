"""Deterministic DSA topic classification for Striver's A2Z playlist lectures."""

import re

TOPICS: tuple[str, ...] = (
    "Arrays & Sorting",
    "Binary Search",
    "Linked List",
    "Stack & Queue",
    "Sliding Window",
    "Trees & BST",
    "Graphs",
    "DP",
    "Greedy",
    "Basics & Maths",
)

# Exact per-video overrides checked before pattern matching so 0 lectures misclassify.
_VIDEO_OVERRIDES: dict[str, str] = {
    "bR7mQgwQ_o8": "Arrays & Sorting",  # Pascal Triangle
    "JDOXKqF60RQ": "Arrays & Sorting",  # Next Permutation
    "eZr-6p0B7ME": "Arrays & Sorting",  # Number of Subarrays with xor K
    "cHrH9CQ8pmY": "Arrays & Sorting",  # Leaders in an Array
    "HGk_ypEuS24": "Arrays & Sorting",  # Sorting Part 1
    "ogjf7ORKfd8": "Arrays & Sorting",  # Merge Sort
    "WIrA4YexLRQ": "Arrays & Sorting",  # Quick Sort
    "IexN60k62jo": "Arrays & Sorting",  # Merge Overlapping Intervals
    "sWf7k1x9XR4": "Trees & BST",       # L38. Flatten a Binary Tree to Linked List
    "_ANrF3FJm7I": "Trees & BST",       # L1. Introduction to Trees
    "BhuvF_-PWS0": "Trees & BST",       # L18. Check if two trees are identical
    "cHT6sG_hUZI": "Greedy",            # L11. Valid Parenthesis String (Greedy Playlist)
    "1ibsQrnuEEg": "Greedy",            # L13. Fractional Knapsack
    "mKfhTotEguk": "Greedy",            # L7. N Meeting in One Room
    "NwBvene4Imo": "Stack & Queue",     # L16. Sliding Window Maximum (Stack & Queue Playlist)
    "z9bJUPxzFOw": "Stack & Queue",     # L18. Implement LRU Cache
    "mzqHlAW7jeE": "Stack & Queue",     # Implement LFU Cache
    "9kdHxplyl5I": "Sliding Window",    # L1. Intro to Sliding Window and 2 Pointers
}


def classify_topic(title: str, video_id: str | None = None) -> str:
    """Return one canonical topic label from TOPICS for a Striver A2Z lecture."""
    if video_id and video_id in _VIDEO_OVERRIDES:
        return _VIDEO_OVERRIDES[video_id]

    t = title.lower()

    # 1. Unambiguous module prefixes first (G-*, DP *, BS-*)
    if re.search(r"(?:^|\b)g-\d+\b", t):
        return "Graphs"
    if re.search(r"\bdp\s*\d+\b|\bdp\b", t):
        return "DP"
    if re.search(r"\bbs\s*-?\s*\d+\b", t):
        return "Binary Search"

    # 2. Explicit playlist tags in titles
    if "stack and queue" in t:
        return "Stack & Queue"
    if "sliding window and 2 pointers" in t or "2 pointers and sliding window" in t:
        return "Sliding Window"
    if "greedy algorithm" in t:
        return "Greedy"
    if "maths playlist" in t:
        return "Basics & Maths"

    # 3. Trees & BST BEFORE Binary Search ("Binary Search Tree" != Binary Search!)
    if re.search(r"binary tree|binary search tree|\bbst\b|morris traversal|tree traversal", t):
        return "Trees & BST"

    # 4. Linked List (including DLL)
    if re.search(r"linked ?list|\bdll\b|\bll\b|merge two sorted.*lists|merge k sorted lists", t):
        return "Linked List"

    # 5. Greedy without playlist suffix
    if re.search(r"fractional knapsack|shortest job first|minimum number of platforms|candy\b", t):
        return "Greedy"

    # 6. Basics, setup, STL, Maths, Intro Recursion (Re 1..5)
    if re.search(
        r"vs code|don.t watch my a2z|c\+\+ basics|complete c\+\+ stl|time and space complexity|"
        r"basic maths|solve any pattern|hashing|re \d+\.",
        t,
    ):
        return "Basics & Maths"

    # 7. Remaining topic keywords (Graphs / DP / Binary Search / Arrays)
    if re.search(r"graph|dijkstra|bellman|floyd|kruskal|prim\b|topological|bipartite|kosaraju|tarjan", t):
        return "Graphs"
    if re.search(r"dynamic programming|knapsack|subsequence|edit distance|memoization|tabulation", t):
        return "DP"
    if re.search(r"binary search", t):
        return "Binary Search"
    if re.search(
        r"array|kadane|2 sum|3 sum|4 sum|reverse pairs|count inversions|missing and repeating|"
        r"set matrix|spiral|rotate matrix|majority element|subarray|longest consecutive|stock buy|"
        r"merge sorted arrays|sort an array",
        t,
    ):
        return "Arrays & Sorting"

    return "Basics & Maths"
