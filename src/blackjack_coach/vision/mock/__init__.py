"""A mock blackjack table: a real game, drawn like a real simulator, with the truth on the side.

It exists so that card recognition can be trained and tested without the user's own simulator.
The parts are separate on purpose:

* ``game``   the cards and the rules, as a list of steps. Knows nothing about pictures.
* ``looks``  what a table can look like: colours, fonts, card styles, layouts, speeds. Chosen by seed.
* ``cards``  draws card faces and backs.
* ``scene``  turns the game's steps into moving things on a virtual clock and draws any moment of it.

``vision.mock_table`` shows a scene in a window, ``vision.replay`` and ``vision.evaluate`` draw it without one.
"""
