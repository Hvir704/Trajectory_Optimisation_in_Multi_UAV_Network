"""Surrogate optima for the validation cells (surrogate_cells.txt, 28 Nov): full-buffer / backlog-aware reach;
(fixed, shared, reserved)."""
SUR = {("paper", "200", "1"): {"full": (9, 8, 4), "backlog": (9, 9, 4)}, ("paper", "200", "2"): {"full": (8, 8, 6), "backlog": (9, 9, 6)},
       ("ring", "200", "1"): {"full": (6, 5, None), "backlog": (6, 5, None)}, ("ring", "200", "2"): {"full": (6, 5, None), "backlog": (6, 5, None)},
       ("paper", "100", "1"): {"full": (4, 3, None), "backlog": (4, 3, None)}, ("paper", "100", "2"): {"full": (4, 3, None), "backlog": (4, 3, None)},
       ("core", "100", "1"): {"full": (4, 7, 3), "backlog": (5, 5, 9)}, ("core", "100", "2"): {"full": (5, 4, 3), "backlog": (6, 6, 12)},
       ("core", "200", "1"): {"full": (25, 18, 7), "backlog": (31, 31, 23)}, ("core", "200", "2"): {"full": (25, 18, 7), "backlog": (31, 31, 22)}}
