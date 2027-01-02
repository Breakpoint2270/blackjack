def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("README.md", ('''**If you move the simulator's window,** the app follows it and says so. If you minimise it, or put another window over
all of it, the panel says **The table is out of sight** and keeps the count until it is back. On a table with nothing
printed on it, a moved window cannot always be found. Then choose the table again, also after you have changed the size
of the window. You can do that at any time, even in the middle of a round: cards that were counted before are not
counted again.

**Next time,** the app looks at the same place on the screen as before. It does not search for a simulator window that
has opened somewhere else, so put it where it was, or choose the table again. Open the simulator first: until it is
there, print on your desktop or in another window at that place can be taken for a card.
''', '''**If you move the simulator's window, scroll the page or zoom it,** the app follows the table and says so. If it has
lost it, the panel says **The table is out of sight. I am looking for it.** and keeps the count. The app then searches
all your screens, also for a larger or smaller table, and goes on when it has found it. That usually takes one or two
seconds. Wait for it before you play on: a card that is dealt and cleared away in the meantime cannot be counted. If
you have minimised the simulator, or another window lies over all of it, take your time. It is found when it is back.

**Next time,** the app finds your table by itself, also if the browser has opened somewhere else or in another size. For
that it keeps one picture of the table without cards in its data folder (`table.png`), until you choose another table.
The pictures that it takes of your screens while it searches are compared with that one and thrown away at once. Like
everything else, they never leave your computer.

**Not every table can be found.** The app goes by what is printed on it, such as words, lines and signs. If there is
hardly anything printed on yours, or if the page is laid out differently now and not just larger or smaller, choose the
table again. You can do that at any time, even in the middle of a round: cards that were counted before are not counted
again. At a table with hardly any print, open the simulator before the app. Until it is there, print on your desktop or
in another window at that place can be taken for a card.
'''), ('''session (in the folder `sessions`) and the trained models. Delete it to start from scratch:
''', '''session (in the folder `sessions`), a picture of your table without cards (`table.png`) and the trained models. Delete
it to start from scratch:
'''))
patch("SPEC.md", ('''* `HandTotal` says what the table prints beside a hand. It is no part of the game''', '''* `HandsCleared` says which hands have been taken off the table while the round goes on, such as that of another player
  who has gone bust. Their cards stay counted. But a first look later in the round does not look for them, and a card
  that comes after it is a new one even if it has the rank of one of these. Before, it was taken for that one, which
  could not be seen at the first look. If a whole such hand lies there at the first look after all, it is that hand.
* `HandTotal` says what the table prints beside a hand. It is no part of the game'''), ('''picture reaches the `TableWatcher`, `app/eyes.py` asks its `TableMemory` whether it shows the table at its place. If
not, it is searched for in a wider picture. If it is found, the app follows it, and the round goes on. If it is not,
the panel says that the table is out of sight, and nothing changes until it is back. A card under something that lies
''', '''picture reaches the `TableWatcher`, `app/eyes.py` asks its `TableMemory` whether it shows the table at its place. If
not, it is searched for in a wider picture. If it is found, the app follows it, and the round goes on. If it is not,
the panel says that the table is out of sight, and nothing changes until it is back.

In the meantime all screens are searched, at once and then after 2, 3, 5, 8 and every 10 seconds (`finder.py`). Small
patches of print that can be told at any size (SIFT) are compared with those of the table. What is found has to have
the shape of the table, at 0.4 to 2.6 times its size, and most parts of the table that have print on them have to look
right there. A search takes about 0.3 seconds on the recognising thread, and the pictures are thrown away after it. A
table found elsewhere or in another size is looked at afresh: new calibration, new watcher, a first look, and the
session sorts out which cards it knows. A table with other print but the same colours is believed to be another one
only when the known one is nowhere else. `TableLook` is the picture of the table as far as it has been seen without
cards. The app keeps it in `table.png` in its data folder, written at most once a minute, and starts with it the next
day. Then nothing else is taken for the table. It is deleted when another table is chosen.

A card under something that lies
'''), ('''The moved, minimised and covered window has a check of its own, `verify.moved_window`. It was not asked for, so it is
listed with a + and does not count.
''', '''The moved, minimised, covered and zoomed window has a check of its own, `verify.moved_window`, which also looks for a
table that is known from another day. It was not asked for, so it is listed with a + and does not count.
'''))
patch("DECISIONS.md", ('''  across the table made its cards count twice. On a table with hardly any print, the colours and the cards have to do.
  Such a table is not always found again.
''', '''  across the table made its cards count twice. On a table with hardly any print, the colours and the cards have to do.
  Such a table is not always found again.
* **The table is found anywhere, and at any zoom.** Until version 1.5 a table that had moved farther, or had another
  size, had to be chosen again, and so it was every day if the browser opened somewhere else. Now all screens are
  searched for it. The comparison pixel by pixel stays the first choice, because it is exact and takes a few
  milliseconds. It works only near the old place and at the same size. Patches that can be told at any size (SIFT, which is
  part of OpenCV) find the rest in 0.3 seconds. A trained network was not needed: of 78 practice tables, 75 to 78 were
  found at each zoom from 60% to 150%, and in 1,440 pictures without the table it was never found. Where print is missing
  there is nothing to compare, and the user has to choose the table.
* **A new zoom is not new print.** On a table with few words, all of them are somewhere else after a zoom, while the
  felt has the same colour. That was taken for the same table with other words on it, and the cards were read at the old
  place. Now the app first searches all screens, and only if the table is nowhere else it believes that the words have
  changed.
* **It starts with yesterday's table.** One picture of the table without cards is kept in the data folder. With it, the
  app knows on the next day what to look for, and reads nothing until it is there. Before, print on the desktop at that
  place could be taken for cards. The picture is written at most once a minute, and deleted when another table is chosen.
  The screens are photographed only while the table is out of sight, and those pictures are never saved or sent.
* **A card that was cleared away is gone.** After a zoom the app compares the cards on the table with those it has
  counted. One that it did not see there could be hidden, so the next card of its rank was taken for it. But a hand of
  another player who has gone bust is often cleared at once, and then a new card was not counted. Now the app remembers
  which hands it has seen go.
'''))
