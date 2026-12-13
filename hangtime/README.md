# Hangtime

[Play Hangtime](https://simonhalvdansson.github.io/hangtime/) · [Explore Lund](https://simonhalvdansson.github.io/hangtime/#explore=lund)

A 3D one-on-one arcade volleyball game for the browser. Pick a court, play a local opponent, or invite a friend. There is no installation for players. The game needs a current browser with WebGL 2 and hardware acceleration. Sound starts after the first interaction.

## Choose a player

Tap the player on the main screen or choose **Character**. Pick a portrait to try the player's default kit. Choose a different jersey color and type a number from 0 to 99 or tap the arrows. The shuffle button selects another player. The last choice is saved automatically. Press **Done** to return. If a friend sends you an invite, you can change your character on the join screen without losing the room code.

| Player | Character | Player | Character |
|---|---|---|---|
| Rufus | Red fox | Pim | Red panda |
| Lumi | Snow hare | Miso | Tuxedo cat |
| Bao | Panda | Lotta | Axolotl |
| Freja | Setter | Nova | Astronaut |
| Ziggy | Moon scout | Bibi | Bumblebee |
| Taro | Bengal tiger | Sprout | Seedling |
| Hilbert | Moose | Cosmo | Space jelly |
| Isak | Polar bear | Ripple | Royal drop |
| Malik | Spiker | Ember | Dragon |
| Pixel | Rally bot | Karl | Mushroom |

All 20 players have the same speed, jump height, dive distance and collision shape. Appearance is cosmetic. The menu and game use the same face, accessories and colors. The match models use fewer polygons to keep play smooth. The two players can pick the same character. Each keeps their own uniform and number, including on rematches.

## Play

Select the name of the location at the bottom of the lobby to open **Choose a court**. The location arrows take you over a globe to the next neighbourhood. Tap the name, choose **Explore** or **Watch rally**, and select **Use court** to keep a previewed location. Your court and settings are remembered in this browser when storage is available.

- **Practice** gives you unlimited time, a returning opponent, and a fresh ball on demand.
- **Play solo** lets you set a 60, 100 or 180 second clock and one of five local opponents.
- **Play a friend** opens a private two-player room. After the guest joins, the host can change the court and set the clock. Both players see the selected court.

Follow the moving ring under the ball. The ring marks where the ball is *now*. The little gold arrow shows your aim. Contact happens automatically. Step under the center, stop and face forward to set the ball high. Chase your own set, jump as the ball descends, and dive just before contact to hit a faster, flatter shot. You may touch it more than once. Gravity increases with each touch up to the 24th contact.

Hangtime uses a ball speed factor of 0.875 and scales gravity by its square. Compared with the first prototype, a centered set stays up for about 2.21 seconds instead of 1.93. You get more time to reach it, with roughly the same travel distance. Running and jump timing are unchanged. These are estimates tuned by watching one-on-one play.

A floor contact gives the opposite side a point. The scorer receives the next serve. If time expires on a tie, the next point wins. Select **Rematch** to keep the series going. The opening serve alternates each game. Both players must opt in online.

| Action | Keyboard and mouse | Xbox | Touch |
|---|---|---|---|
| Move and aim | WASD or arrows | Left stick or D-pad | Drag on the left |
| Jump | Space | A | Jump |
| Dive | Shift or X | X or B | Dive |
| Turn camera | Drag or Q and E | Right stick | Drag on the right |
| Center camera | C | Press right stick | Double-tap on the right |
| Pause | Esc | Menu | Pause button |
| New practice ball | R | Y | Circular arrow |
| Skip fly-in | Space or Enter | A | Skip |

For a controller, connect it first and press a button with the game in focus. Use the D-pad or left stick to move through menus, A to select, B to go back, and LB or RB to change venues in the lobby. Vibration depends on the browser and controller. On touchscreens, the stick follows your starting thumb position. You can also force **Touch controls** on in Settings. Try **Graphics → Low** for slower phones or disable **Motion** for less camera motion and fewer effects.

## Explore the neighbourhoods

**Explore** pulls back over the live court. Two local bots play while you look around. Use the bottom arrows to travel between 48 named views, including 12 in Lund. Select the current view name to return to orbit. You can also drag freely. The camera rises to clear rooftops. The camera icon hides the interface for screenshots. Tap the view to bring it back. **Watch rally** returns to a player-level view.

| Action | Keyboard and mouse | Xbox | Touch |
|---|---|---|---|
| Orbit | Drag or arrow keys | Right stick | Drag |
| Pan | WASD, Shift-drag or right drag | Left stick | Drag two fingers |
| Zoom in or out | Scroll or E and Q | RT and LT | Pinch |
| Next or previous viewpoint | ] and [ | D-pad right and left | Lower arrows |
| Return to orbit | R | X | View name |
| Change court | Upper arrows | RB and LB | Upper arrows |
| Switch camera | V | Y | Watch rally or Explore |
| Show controls after hiding | Tap the scene or H | A or B | Tap the scene |
| Skip a location flight | Space, Enter or Esc | A, B or Menu | Skip |

The address bar follows the current named view. Send its URL to share a starting angle. It opens a local two-bot exhibition and leaves the recipient’s chosen court alone. A link to a named view always opens at its preset angle. Append one of these fragments to the game’s URL, including a GitHub Pages project URL.

| Location | URL fragment |
|---|---|
| Orbit LTH | `#explore=lund` |
| Hilbert Café | `#explore=lund/hilbert-cafe` |
| LTH tram stop | `#explore=lund/sparvagen` |
| Kårhuset | `#explore=lund/karhuset` |
| Katarinahissen | `#explore=stockholm/katarinahissen` |
| Consulting slides | `#explore=bcg/strategy-deck` |
| The duck’s ads | `#explore=bcg/duck-accounting` |
| Harmonic | `#explore=harmonic/harmonic-dark` |
| Watch two bots play in Lund | `#rally=lund` |

A friend match requires the separate room link or code. Opening a tour link never contacts the room service.

## Publish on GitHub Pages

This directory contains the editable project and the runnable game. The existing site workflow serves the files directly under `hangtime/`. After editing, run `npm ci` and then `npm run site` here to build, run the tests and refresh the files that Pages serves. Commit those files with the source changes. To serve it as a standalone site, use the contents of `dist/` after building.

The prebuilt site archive contains the contents of the publishing directory. Extract its contents into the root of the publishing branch or into its `docs/` folder. Keep `index.html`, `game.js`, `game.css`, `assets/`, `NOTICES.txt` and `.nojekyll` together. Keep the capitalization of the filenames.

In the repository, open **Settings → Pages → Build and deployment**, select **Deploy from a branch**, select that branch and the folder containing `index.html`, and save. See [GitHub’s publishing instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site). The site uses relative URLs and can live under a repository subpath. No build server, secret key or backend is required for the supplied configuration.

Use the public HTTPS address for friend links. An address beginning with `127.0.0.1` or `localhost` only points to the device opening it. The separate `Hangtime.html` is a self-contained alternative for local play. A local file offers a room code instead of a link. If a browser limits local files, use the hosted version or the local server below.

## Connect two players

1. Open the game on both devices. The host selects **Play a friend → Create room** and waits for the room to be ready.
2. Send the seven-character code or a copied link privately. The guest can open that link or paste the code into **Play a friend**, then select **Join**.
3. Check both portraits in the room. The host can select the court thumbnail to change the venue, pick a match length and start the game. Keep both tabs open. A backgrounded tab can pause play, and a sleeping device may disconnect. If that happens, create a fresh room.
4. At the final score either player can request a rematch. The other player selects **Accept rematch**.

Both players should use the same game build. The two browsers exchange their character ID, kit ID and jersey number. The host can start once the other player's choices are available. Each game builds its own models locally from this information. Room codes use [PeerJS Cloud](https://peerjs.com/client/faq) for signaling. Two tabs on the same origin can discover each other with BroadcastChannel. Gameplay goes over a WebRTC data channel. The host runs the physics at 120 Hz and sends snapshots at roughly 30 Hz. The guest predicts movement between updates and replays unacknowledged inputs. The host decides contacts and points.

If signaling is unavailable, both players can choose **Direct invite**. The host chooses **Make invite**, the guest pastes it and selects **Make reply**, then the host pastes the reply and chooses **Connect**. This uses WebRTC session descriptions and Google STUN. Share invites only with someone you trust. WebRTC can expose network addresses to the other player. Direct invite is an alternative to the room service and cannot guarantee a route across restrictive networks. The project does not run its own TURN relay. If both methods fail, try a different network.

Solo, practice, and the court tour run locally. The game uses no microphone, camera, or account. Settings and character selection use the local storage key `hangtime.v1` in the browser. When storage is blocked they last for the current session. Clearing site data removes the saved settings.

## Courts

Each court floats in an original, stylized model of its surroundings. The architecture, vegetation, quays, tracks, boats, vehicles and characters have depth. The seven location thumbnails are stills from the game. Sky and water use shaders, and a second camera renders reflections. The graphics setting lets slower devices skip that second render. The same physical court bounds apply everywhere.

### Lund

The [tilted view of Lund](https://www.google.com/maps/place/Lund,+Sweden/@55.7092867,13.2073791,149a,35y,39.36t/data=!3m1!1e3!4m6!3m5!1s0x4653907c03e75a3b:0x4019078290e7a70!8m2!3d55.7046601!4d13.1910073!16zL20vMDN6djJ0?entry=ttu&g_ep=EgoyMDI2MTIwOS4wIKXMDSoASAFQAw%3D%3D) and the [LTH campus plan](https://www.lth.se/fileadmin/lth/institutioner/campuskarta_lth.pdf) guided the relative positions of the buildings and lake. The streets and distances are compressed for the game. All geometry and materials are built locally. The game downloads no Google imagery, tiles or meshes.

Follow the cycle path past [Sjön Sjön](https://www.student.lth.se/en/lth-campus), the telephone box, the willow and the [fountain sculpture](https://www.lth.se/article/det-pinsamma-var-ju-att-glaset-sprack/). The west side features Matematik & fysik, the F moose, Hilbert Café, Märkesbacken and Annexet. The east side features Industriell ekonomi, the I polar bear, E-huset and M-huset. The orange and burgundy teams draw on [the student union sections](https://tlth.s3.eu-west-1.amazonaws.com/documents/2/Reglemente_2019-05-07.pdf#page=25).

Look for the [grass tramway](https://www.arkitekt.se/arkitekturpris/trafikverkets-arkitekturpris/sparvag-i-lund-vinner-arkitekturpris/) and two articulated trams, the projecting [Kårhuset entrance](https://fof.se/artikel/snygghetsstudie-brot-inte-mot-etikprovningslagen/), the [science centre](https://www.vattenhallen.lu.se/om-oss/om-oss/), Studiecentrum’s roof lantern, the lab roofs, and the [Helsingkrona tower](https://fojab.se/projekt/helsingkrona-nation/).

### Other stops

| Court | Look for |
|---|---|
| Stockholm | Södermalm from Slussen. The winding lift, [Gondolen](https://gondolen.se/kontakta-oss/), [Katarinahuset](https://ahouse.se/destination/katarinahuset/), Katarina kyrka, a metro train, passenger ferries and a sailboat. |
| Trollbäcken | Sunset around Kumlabadet and Drevviken in [Tyresö](https://www.tyreso.se/bad), two shores of villas, a boat club, kiosk and kayak. |
| Gløshaugen | [NTNU](https://www.regjeringen.no/globalassets/upload/kd/hoeringsdok/2010/201001140/ntnu_gloeshaugen.pdf#page=10), twin towers, a snowy market, an ice rink and northern lights above Trondheim. |
| BCG | An imagined rooftop above [Gustav Adolfs torg](https://careers.bcg.com/global/en/locations/sweden). The slides, animal consultants, Bird Consulting Group and tax ads are fictional jokes. |
| Harmonic | A time–frequency landscape, floating phones, a keyboard bridge, Lissajous curves and a spectrogram driven by the actual soundtrack. The screens draw on [Simon’s Harmonic article](https://simonhalvdansson.github.io/posts/harmonic-3/index.html) and the [app screenshots](https://play.google.com/store/apps/details?hl=en-US&id=com.simon.harmonichackernews). The stories and art were created for the game. |
| Värmdö | Autumn at [Värmdö gymnasium](https://vgy.se/) by Gullmarsplan. Look for the moving gondola on Globen, schoolyard tables, hoops, a football match and the metro. |

## Build and test

The project includes the model weights, fonts and artwork. Node.js 24.14 was used for this build. From the directory containing `package.json`, run the following commands.

```sh
npm ci
npm test
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open [the local game](http://127.0.0.1:8000/). The last command runs until you stop it. `npm test` builds and runs the Node tests. `npm run build` alone regenerates the static site in `dist/` and the embedded single-file build at `portable/Hangtime.html`. Rebuild after changing the source. All runtime artwork, fonts, sounds and bot weights are local. The reference gameplay videos are not needed to build or run Hangtime.

Letters are prebuilt in `src/letters.json`. Regenerate them only if needed using `python3 tools/letters.py` after installing fontTools and Brotli. The script reads Rubik from the local npm dependencies. Run `node tools/logo.mjs` to regenerate the SVG wordmark and volleyball icon from the same curves.

### Where to make changes

| Files | Purpose |
|---|---|
| `src/sim.js` | Shared fixed-step physics, jump and dive recovery, heading-based contacts, curved net edge, sloped perimeter, wall bounces, scoring and sudden death. The constants are estimates tuned from reference footage. |
| `src/main.js`, `src/interface.js`, `src/input.js`, `src/style.css` | Match flow, lobby, settings, input devices and the responsive HUD. |
| `src/lobby.js`, `src/sign.js`, `src/veranda.js`, `src/mascot.js`, `src/face.js`, `src/plush.js` | 3D menu, raised lettering and animated player. The DOM buttons remain the keyboard and accessibility targets. |
| `src/roster.js`, `src/features.js`, `src/back.js` | Character and kit definitions, validation, costume geometry, tails and wings. The selector uses a 5 × 4 sheet of rendered heads in roster order. |
| `src/journey.js`, `src/globe.js`, `src/islets.js` | Camera transitions, globe, miniature islands and destination marker. |
| `src/explore.js`, `src/viewpoints.js`, `src/clearance.js`, `src/tour-link.js` | Touch, mouse and controller tour, elevation checks, named views and links. |
| `src/model.js`, `src/weather.js`, `src/architecture.js`, `src/gardens.js` | Indexed neighbourhood meshes in spatial cells, baked sunlight and ambient shading, water, façades and trees. |
| `src/places.js`, `src/court.js`, `src/ground.js` | Assemble and animate the current scene. The location modules build the individual neighbourhoods. |
| `src/campus.js`, `src/sparvag.js`, `src/vattenhallen.js`, `src/lund.js` | Lund campus, trams, Vattenhallen and the two student sections. |
| `src/slussen.js`, `src/lake.js`, `src/winter.js`, `src/torg.js`, `src/boardroom.js`, `src/harmonic.js`, `src/frequency.js`, `src/school.js` | The other six locations. |
| `src/traffic.js`, `src/boats.js`, `src/crowd.js` | Trains, buses, ferries, kayaks, visitors and cyclists. |
| `src/scene.js`, `src/players.js`, `src/kit.js`, `src/camera.js` | Three.js scene, articulated players, effects, fly-in and follow camera. |
| `src/audio.js`, `src/spectrum.js` | Web Audio score, cues and live spectrum display. |
| `src/link.js`, `src/protocol.js`, `src/prediction.js` | Signaling, data validation and guest prediction. |
| `src/bot.js`, `src/weights.js`, `training/` | Opponent movement, shot selection, trained network, self-play and rating calibration. |
| `src/crest.js`, `assets/` | Hangtime sign curves, the player selector, venue thumbnails and other game art. |

## Local opponents and training

The five opponents share a shot-value network and use different reaction delays, prediction errors, movement speeds and shot-selection policies. The controller simulates the descending ball, chooses an intercept, and presses the same move, jump and dive inputs as a player. A 16 → 48 → 32 → 10 network scores a set, three deep lanes, three shorter drives and three diving attacks. Inference runs directly in browser JavaScript with the bundled weights.

Training used five rounds of 3,400 simulated matches with increasing reliance on the learned policy. A point gives each successful contact a signed win or loss return discounted by 0.84 for each later contact. PyTorch fits the estimated return for the selected action. The run generated 802,658 labeled contacts before reflection augmentation. The first round explores from a hand-coded policy, and later rounds use the prior candidate. The last three rounds form a rolling replay buffer.

The displayed ratings come from 6,000 additional simulated 100-second matches, with 500 games for each of 12 pairings. They compare these bots with one another. Rival anchors the scale at 1,200. There is no human leaderboard.

| Opponent | Bot Elo | Win rate against the previous tier |
|---|---:|---:|
| Rookie | 720 | — |
| Club | 950 | 80% |
| Rival | 1,200 | 81% |
| Ace | 1,390 | 74% |
| Legend | 1,780 | 89% |

The shipped weights are ready to play. To retrain, use Node and a Python environment with NumPy and CPU PyTorch. PyTorch 2.7.1 was used here. Keep a copy of the shipped weights if you wish to preserve the current ladder.

```sh
python3 training/train.py
node training/ladder.mjs 500
npm test
```

Training writes temporary files in `training/` and replaces `src/weights.js` when all five rounds complete. CPU and library differences may change the result. After retraining or changing the physics, review the ladder and update the ratings in `src/interface.js` as needed. `training/validation.txt` contains the original training and ladder output. The original third-party package and font licenses are collected in `NOTICES.txt`.
