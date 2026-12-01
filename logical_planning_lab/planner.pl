% Laboratory - Logical Reasoning for Planning
% Section 7: Optional Extension - Prolog as a Logical Verifier (Tasks 6-8)

% --- Task 6: Warehouse Connectivity Facts ---
connected(a, b).
connected(b, a).
connected(b, c).
connected(c, b).

% Movement rule
can_move(X, Y) :-
    connected(X, Y).

% --- Task 7: Plan Verification Rule ---
valid_move(X, Y) :-
    connected(X, Y).

% --- Task 8: Logical Reasoning Chain ---
wet_road.

slippery :-
    wet_road.

reduce_speed :-
    slippery.

% Example Queries (to run in SWI-Prolog):
% ?- can_move(a, b).       % Expected: true.
% ?- can_move(a, c).       % Expected: false.
% ?- valid_move(a, b).     % Expected: true.
% ?- valid_move(b, c).     % Expected: true.
% ?- valid_move(a, c).     % Expected: false.
% ?- reduce_speed.         % Expected: true.
