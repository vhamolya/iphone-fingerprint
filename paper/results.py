"""The numbers the paper reports, copied from the post's tables (vhamolya.com/blog/which-iphone-took-this-photo/).

The Flickr photos behind them cannot be shared, so the paper's figures are drawn from these values. If a number
changes in the post, change it here and rebuild the figures with `uv run paper/make_figures.py`.
"""

# Line-ups of 15 phones per model: share of tests where the right phone ranked first (%), its 95% bootstrap
# interval over phones, and the share with five new photos (None: not measured). Release order.
LINEUPS = [
    # model,               1 photo, low, high, 5 photos
    ('iPhone 5s',            73, 52, 87, 81),
    ('iPhone 6',             74, 56, 89, 79),
    ('iPhone 6s',            70, 42, 88, 81),
    ('iPhone SE (2016)',     82, 64, 100, 95),
    ('iPhone 7',             64, 39, 93, 70),
    ('iPhone 8',             81, 59, 97, 80),
    ('iPhone X',             75, 57, 94, 84),
    ('iPhone XR',            78, 62, 92, 91),
    ('iPhone 11',            52, 29, 70, 81),
    ('iPhone 11 Pro',        68, 49, 84, 88),
    ('iPhone 12',            78, 58, 92, 94),
    ('iPhone 13',            79, 62, 96, 98),
    ('iPhone 14',            82, 61, 95, 94),
    ('iPhone 14 Pro',        84, 69, 96, 100),
    ('iPhone 15',            43, 27, 61, 73),
    ('iPhone 15 Pro',        43, 29, 58, 71),
    ('iPhone 15 Pro Max',    49, 29, 67, 73),
    ('iPhone 16',            36, 22, 57, 54),
    ('iPhone 16 Plus',       40, 21, 62, None),
    ('iPhone 16 Pro',        39, 22, 50, 60),
    ('iPhone 16 Pro Max',    42, 20, 67, 37),
    ('iPhone 16e',           64, 54, 81, None),
    ('iPhone 17',             9,  0, 27, None),
    ('iPhone 17 Pro',        30,  4, 56, None),
    ('iPhone 17 Pro Max',    40, 22, 59, None),
    ('iPhone Air',           22, 10, 38, 17),
    ('iPhone 17e',           72, 45, 89, 87),
    ('iPhone 18 Pro',        35, 19, 56, None),
]

# PCE between the averaged noise of two disjoint groups of strangers who own the same model. Release order.
STRANGERS = [
    ('iPhone 5s', 23), ('iPhone 6', 86), ('iPhone 6 Plus', 66), ('iPhone 6s', 46), ('iPhone 7', 26),
    ('iPhone 8', 26), ('iPhone X', 14), ('iPhone XS', 4), ('iPhone XR', 8), ('iPhone 11', 2), ('iPhone 11 Pro', 0),
    ('iPhone SE (2020)', 3), ('iPhone 12', 7), ('iPhone 12 Pro', 3), ('iPhone 13', 1), ('iPhone 13 Pro', 15),
    ('iPhone 14', 4), ('iPhone 14 Pro', 10), ('iPhone 15', 43), ('iPhone 15 Plus', 65), ('iPhone 15 Pro', 129),
    ('iPhone 15 Pro Max', 124), ('iPhone 16', 10_314), ('iPhone 16 Plus', 15_281), ('iPhone 16 Pro', 16_457),
    ('iPhone 16 Pro Max', 13_790), ('iPhone 16e', 3_619), ('iPhone 17', 55_033), ('iPhone 17 Pro', 27_531),
    ('iPhone 17 Pro Max', 53_094), ('iPhone Air', 50_411), ('iPhone 17e', 14_564), ('iPhone 18 Pro', 50_089),
    ('iPhone 18 Pro Max', 34_239),
]

# Re-saving every photo the same way: 36 phones of 11 models, share ranked first (%).
RESAVE_ORIGINAL = 76
RESAVE = [
    ('Resize', '70%', 81), ('Resize', '50%', 79), ('Resize', '30%', 75),
    ('JPEG', 'Q95', 76), ('JPEG', 'Q90', 73), ('JPEG', 'Q80', 67), ('JPEG', 'Q70', 63),
    ('Msg.', 'copy', 58),   # a messenger-style copy
]
