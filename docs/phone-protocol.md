# gaze-overlay phone protocol, version 1

This document specifies how an iPhone app sends ARKit face-tracking data to gaze-overlay on a
Windows PC over the local network. It is complete on its own: an implementer needs this file
and the test vectors in [`phone-protocol-vectors.txt`](phone-protocol-vectors.txt), nothing
else. The Windows implementation of the wire format and cryptography is the `gaze-phone` crate
(`crates/gaze-phone`); its tests check it against the same vectors.

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are used as in RFC 2119.

Contents:

1. [Overview](#1-overview)
2. [Network](#2-network)
3. [Pairing](#3-pairing)
4. [Cryptography](#4-cryptography)
5. [Packet](#5-packet)
6. [Body and records](#6-body-and-records)
7. [Messages](#7-messages)
8. [Session lifecycle](#8-session-lifecycle)
9. [Clock](#9-clock)
10. [Coordinate frames and orientation](#10-coordinate-frames-and-orientation)
11. [What the ARKit documentation confirms](#11-what-the-arkit-documentation-confirms)
12. [Extending the protocol](#12-extending-the-protocol)
13. [Security considerations](#13-security-considerations)
14. [Test vectors](#14-test-vectors)
15. [Notes for the iOS app](#15-notes-for-the-ios-app)
16. [Notes for the Windows side](#16-notes-for-the-windows-side)

## 1. Overview

- **PC**: gaze-overlay. It listens on one UDP port, only while the user has turned the phone
  input on and tracking needs it. It answers only authenticated packets.
- **Phone**: an iPhone with a TrueDepth camera running the companion app. It runs an ARKit
  face-tracking session and sends one FRAME per ARKit frame (normally 60 per second).

```
phone                                   PC
  | HELLO (counter 0, 1, ... every 1 s)  |   until answered
  |------------------------------------->|
  |                              WELCOME |   PC picks its session ID; session keys exist now
  |<-------------------------------------|
  | FRAME, FRAME, FRAME ...              |   one per ARKit frame
  |------------------------------------->|
  |                               STATUS |   every 500 ms: "connected", clock echo
  |<-------------------------------------|
  | BYE (either side, best effort)       |
  |<------------------------------------>|
```

Every packet is encrypted and authenticated with AES-256-GCM under keys derived from a
256-bit pairing key that the phone gets from a QR code on the PC's screen. Each session uses
fresh random session IDs from both sides, so keys and nonces never repeat, even after a
restart, and nothing about counters has to be stored.

All multi-byte integers on the wire are **little-endian**. Floats are IEEE 754 binary32
(`f32` / Swift `Float`), little-endian. Times are unsigned 64-bit nanoseconds.

## 2. Network

- **Transport:** UDP, unicast only. No multicast, no broadcast, no Bonjour/mDNS, no relay,
  no internet service, no analytics, on either side.
- **Local network only.** The addresses the protocol may use are:
  - IPv4: private `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`; link-local
    `169.254.0.0/16`; loopback `127.0.0.0/8`.
  - IPv6: loopback `::1`; link-local `fe80::/10`; unique local `fc00::/7`.
  - An IPv4-mapped IPv6 address (`::ffff:a.b.c.d`) counts as its IPv4 address.

  Anything else (public addresses, carrier-grade NAT `100.64.0.0/10`, multicast,
  broadcast, unspecified) is not local.
- The **PC** MUST drop, without any processing or reply, every datagram whose source
  address is not local.
- The **phone** MUST refuse a pairing string that lists an address that may not appear in a
  pairing string (section 3.4), and MUST NOT send to any other address.
- **Port:** the PC's port is in the pairing string. The default is **47474**; the user may
  change it on the PC. The phone sends from an ephemeral port of its choice. While searching it
  may use a different local port per candidate address (section 15.3); after the first valid
  WELCOME it keeps to the port that WELCOME arrived on.
- **Datagram sizes:** a receiver MUST drop datagrams shorter than 72 bytes or longer than
  1472 bytes. A version 1 sender MUST NOT send datagrams longer than 1200 bytes (so no IP
  fragmentation on any normal LAN). The largest version 1 packet, a FRAME with every record,
  is 708 bytes.
- **Replies** go to the source address and port of the packet being answered (for STATUS:
  of the newest authenticated packet of the session), and MUST be sent from the local address
  and port that packet was sent to, so that a phone using a connected UDP socket receives
  them.

## 3. Pairing

### 3.1 The pairing key

The PC creates the **pairing key**: 32 bytes from the operating system's cryptographic
random number generator. It is the only long-term secret. The PC holds at most one pairing
key in version 1; pairing a phone again creates a new key, which ends the old pairing.

- The PC SHOULD store it protected for the current user (on Windows, DPAPI).
- The phone MUST store it in the Keychain, not synchronised to other devices
  (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`, no `kSecAttrSynchronizable`).
- Neither side logs it, shows it after pairing (except the PC on request, section 3.5), or
  sends it over the network.

### 3.2 Key ID

`key_id = HKDF-SHA256(ikm = pairing key, salt = empty, info = "gaze-overlay phone v1 key id", L = 8)`

Eight bytes, sent in clear in every packet so that the receiver can drop packets of another
pairing before doing any cryptography. It reveals nothing about the key.

### 3.3 Pairing code

The pairing key as text, for the QR code and for typing it by hand:

1. `checksum` = the first 3 bytes of `SHA-256("gaze-overlay phone v1 pairing code" || key)`
   (the ASCII string, without a terminator, followed by the 32 key bytes).
2. `code` = base32 of the 35 bytes `key || checksum`, with the RFC 4648 alphabet
   `ABCDEFGHIJKLMNOPQRSTUVWXYZ234567`, most significant bit first, **no padding**. 35 bytes
   are 280 bits, exactly 56 characters.
3. For display, the PC groups the code in 14 groups of 4 separated by `-`:
   `AAAQ-EAYE-AUDA-...`.

Parsing a code (both sides use the same rules, in the QR code and when typed):

- remove spaces, tabs and `-`;
- convert to upper case;
- read `0` as `O`, `1` as `I`, `8` as `B` (look-alikes; these digits are not in the
  alphabet);
- the result MUST be exactly 56 characters of the alphabet; decode to 35 bytes;
- the last 3 bytes MUST equal the checksum computed from the first 32; otherwise the code
  has a typing mistake and is refused.

### 3.4 Pairing string and QR code

The QR code holds the **pairing string**, UTF-8 (ASCII in practice), byte mode:

```
GZPAIR1;v=1;p=47474;a=192.168.1.20,10.0.0.7;k=AAAQEAYEAUDAOCAJBIFQYDIOB4IBCEQTCQKRMFYYDENBWHA5DYPXQTVE
```

- It starts with exactly `GZPAIR1` (the pairing-string format; independent of the protocol
  version), followed by fields, each `;name=value`.
- Leading and trailing whitespace of the whole string is ignored; nothing else is.
- Field names are lower-case ASCII letters. Each MUST appear at most once. Unknown names
  are ignored (later versions may add fields). `v`, `p`, `a` and `k` are required.
- Empty fields (`;;`, a trailing `;`) make the string invalid.
- At most 512 bytes.

| Field | Value |
|---|---|
| `v` | Protocol versions the PC speaks, decimal 1 to 255 without leading zeros, comma-separated, no duplicates, at most 16 (`1`). The phone uses the highest version both speak; if there is none it says the PC or the app needs updating. |
| `p` | UDP port, decimal 1 to 65535, no leading zeros. |
| `a` | 1 to 4 PC addresses, comma-separated, in the PC's order of preference: IPv4 dotted decimal, or IPv6 text (RFC 5952; no zone, no brackets). Each MUST be IPv4 private, IPv4 link-local, loopback, or IPv6 unique local (`fc00::/7`). IPv6 link-local is not allowed here (it needs an interface zone the string cannot carry); IPv4-mapped IPv6 is not allowed (write the IPv4 address). |
| `k` | The pairing code (section 3.3), normally ungrouped. |

The phone MUST reject the whole string if any field is invalid, including any address that
is not allowed. The PC SHOULD list only the addresses of its active LAN interfaces, at most
3 (a QR code of version 7 or less then holds it at error-correction level M).

### 3.5 Manual entry

If scanning is impossible, the PC shows the same information as text: its addresses, the
port, and the grouped pairing code. The phone offers a form with these three fields and builds
the same `PairingInfo` (versions = 1). The full 256-bit key is typed; nothing is shortened,
so manual entry is exactly as strong as the QR code. The checksum catches typing mistakes.

### 3.6 Unpairing and key rotation

- **On the PC**, "Unpair" (or pairing a new phone) deletes the pairing key. Before deleting
  it, the PC SHOULD send BYE with reason `UNPAIRED` (4) to an active session. From then on
  every packet with the old key ID is dropped silently.
- **On the phone**, "Forget this PC" deletes the stored pairing. An authenticated BYE with
  reason `UNPAIRED` SHOULD also delete it, with a message saying the PC removed the pairing.
- There is no automatic rotation of the pairing key: every session already uses fresh keys
  (section 4.2). If the QR code or code may have been seen by someone else (for example on a
  screen share), the user pairs again, which creates a new key.

## 4. Cryptography

Only standard primitives, all available in Windows CNG (`bcrypt.dll`) and Apple CryptoKit:

| Primitive | Use | Windows CNG | CryptoKit |
|---|---|---|---|
| SHA-256 | pairing code checksum | `BCRYPT_SHA256_ALG_HANDLE` | `SHA256` |
| HKDF-SHA-256 (RFC 5869) | key ID, all keys | HMAC-SHA-256 (`BCRYPT_HMAC_SHA256_ALG_HANDLE`) per RFC 5869 | `HKDF<SHA256>` (iOS 14+) |
| AES-256-GCM, 96-bit nonce, 128-bit tag | every packet | `BCRYPT_AES_GCM_ALG_HANDLE` | `AES.GCM` |
| CSPRNG | pairing key, session IDs | `BCryptGenRandom(BCRYPT_USE_SYSTEM_PREFERRED_RNG)` | `SecRandomCopyBytes` or `SymmetricKey(size: .bits256)` |

"salt = empty" in HKDF means a zero-length salt, which RFC 5869 defines as 32 zero bytes;
both give the same result (CryptoKit accepts an empty `Data` salt).

### 4.1 Session IDs

- **Phone session ID** (16 bytes): random, chosen by the phone when it starts a session (a new
  connection attempt). A new session MUST use a new random value: after an app restart, after
  a timeout, after a BYE. It MUST NOT be derived from a time or counter. All zeros is
  reserved; if the generator returns all zeros, draw again.
- **PC session ID** (16 bytes): random, chosen by the PC when it accepts a phone session,
  non-zero. The PC uses the same value for every WELCOME it sends for that phone session.

### 4.2 Keys

All keys are 32 bytes (AES-256). `||` is concatenation; info strings are ASCII without a
terminator.

| Key | Derivation | Seals |
|---|---|---|
| hello | `HKDF-SHA256(ikm = pairing key, salt = phone session ID, info = "gaze-overlay phone v1 hello", L = 32)` | HELLO |
| phone_to_pc | `HKDF-SHA256(ikm = pairing key, salt = phone session ID \|\| PC session ID, info = "gaze-overlay phone v1 phone to pc", L = 32)` | FRAME, the phone's BYE |
| pc_to_phone | `HKDF-SHA256(ikm = pairing key, salt = phone session ID \|\| PC session ID, info = "gaze-overlay phone v1 pc to phone", L = 32)` | WELCOME, STATUS, the PC's BYE |

### 4.3 Nonce and counter

- Each packet carries a 64-bit **counter** in its header. The 12-byte nonce is the counter
  as 8 bytes little-endian followed by 4 zero bytes:
  `nonce = counter_le64 || 00 00 00 00`.
- Each sender keeps one counter **per key**, starting at 0 and increasing by exactly 1 for
  every packet sealed with that key, whatever the packet type or destination:
  - the phone: one counter for its HELLOs (every HELLO it sends in the session, to any
    address), one for its phone_to_pc packets (FRAMEs and BYE);
  - the PC: one counter per session for its pc_to_phone packets (WELCOMEs, STATUSes and BYE).
- A sender MUST NOT use a counter above 2^32 - 1 (receivers drop such packets); the phone
  starts a new session before that (at 60 frames per second it takes more than two years).

**Why a nonce never repeats under a key.** The hello key is unique to one phone session ID,
and the phone's HELLO counter never repeats within the session. The session keys are unique to
a pair of session IDs that both sides draw at random per session, and each direction has its
own key and counter. Nothing is reused after a restart, because a restart always starts a new
session with new random IDs. If the PC restarts while the phone keeps retrying a HELLO, the
new PC process draws a new PC session ID, so it gets new session keys and its counter starting
again at 0 is safe. The only state either side keeps across restarts is the pairing key.

### 4.4 Sealing and opening

- **Associated data:** the 56 header bytes (section 5), exactly as sent.
- **Plaintext:** the body (section 6).
- **Datagram:** `header || ciphertext || tag`; the ciphertext has the body's length, the tag
  is 16 bytes.

CryptoKit: `AES.GCM.seal(body, using: key, nonce: AES.GCM.Nonce(data: nonce), authenticating:
header)` gives `ciphertext` and `tag`; send `header + ciphertext + tag`. To open:
`AES.GCM.SealedBox(nonce: ..., ciphertext: ..., tag: ...)` and `AES.GCM.open(_:using:authenticating:)`.

### 4.5 Replay window

Each receiver keeps, per key it receives under, the highest counter accepted so far and a
64-bit bitmap of the 64 counters at and below it (the sliding window of RFC 4303 section 3.4.3
and RFC 6347 section 4.1.2.6):

- a counter above the highest is accepted (the window slides);
- a counter at most 63 below the highest is accepted if its bit is not set;
- anything else (a repeat, or 64 or more below the highest) is dropped;
- the window is updated **only after** the packet authenticated. A receiver MAY check it
  before decrypting to skip obvious replays.

Application rule: the PC uses a FRAME only if its counter is higher than that of every FRAME
used before in the session; an older one (reordered) is counted but not used.

Replaying a whole earlier session does not work either: data packets are only accepted for a
PC session ID that this PC process created in response to a HELLO (section 8.2), and those
keys depend on a fresh PC session ID.

## 5. Packet

| Offset | Size | Field | Value |
|---:|---:|---|---|
| 0 | 4 | magic | `47 5A 50 48` (ASCII `GZPH`) |
| 4 | 1 | version | `1` |
| 5 | 1 | type | see below |
| 6 | 2 | reserved | `00 00` |
| 8 | 8 | key_id | section 3.2 |
| 16 | 16 | phone_session | phone session ID; never all zeros |
| 32 | 16 | pc_session | all zeros in HELLO; the PC session ID in every other type |
| 48 | 8 | counter | u64 little-endian, at most 2^32 - 1 |
| 56 | n | ciphertext | the encrypted body |
| 56 + n | 16 | tag | AES-GCM tag |

| Type | Name | Direction | Key |
|---|---|---|---|
| `0x01` | HELLO | phone to PC | hello |
| `0x02` | WELCOME | PC to phone | pc_to_phone |
| `0x03` | STATUS | PC to phone | pc_to_phone |
| `0x04` | BYE | either | phone_to_pc from the phone, pc_to_phone from the PC |
| `0x10` | FRAME | phone to PC | phone_to_pc |

Other type values are reserved; receivers drop them before any cryptography.

### 5.1 Receiving, in this order

A receiver MUST perform these steps in order and drop the datagram, **without any reply**, at
the first failure:

1. (PC only) The source address is local (section 2).
2. The size is 72 to 1472 bytes.
3. Magic, version 1, reserved bytes zero, known type.
4. The type travels in this direction (the PC accepts HELLO, FRAME, BYE; the phone accepts
   WELCOME, STATUS, BYE).
5. The counter is at most 2^32 - 1; `phone_session` is not all zeros; `pc_session` is all
   zeros exactly when the type is HELLO.
6. `key_id` is the current pairing's key ID.
7. The key is available: for HELLO, the hello key derived from `phone_session` (the PC
   rate-limits these derivations, section 8.2); for every other type, the session
   `(phone_session, pc_session)` MUST be one this process created (PC) or accepted (phone),
   not merely one whose keys could be derived.
8. The replay window does not reject the counter (optional early check).
9. AES-GCM opens with the nonce from the counter and the header as associated data.
10. The replay window accepts the counter.
11. The body decodes (section 6); it is used.

Steps 2 to 9 are cheap checks before the expensive one, and nothing that failed any step is
ever answered. A packet that authenticates but fails step 11 is dropped too (its counter
stays used).

## 6. Body and records

The decrypted body is a sequence of **records**:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 2 | tag, u16 |
| 2 | 2 | length of the value in bytes, u16 |
| 4 | length | value |

Rules:

- The records fill the body exactly. A record header or value that runs past the end makes
  the body invalid.
- Tag 0 is invalid. A tag MUST NOT appear twice in one body.
- **Senders** write records in ascending tag order (so that encoders produce identical
  bytes, which the test vectors check). **Receivers** accept any order.
- Receivers **skip unknown tags**, and known tags that are not defined for the packet type.
- A known record whose value is **shorter** than its defined size makes the body invalid.
  A **longer** one is accepted: the receiver reads the defined fields and ignores the rest (a
  later version may append fields).
- Reserved bytes and bits MUST be sent as zero and MUST be ignored by receivers.
- Every `f32` in a known record MUST be finite: a NaN or infinity makes the body invalid.
- Strings are UTF-8, 1 to 64 bytes, without terminator, and MUST NOT contain control
  characters (Unicode category Cc: U+0000 to U+001F and U+007F to U+009F).
- A body missing a required record is invalid.

Tag ranges: `0x0001`-`0x00FF` version 1 and its compatible additions; `0x0100`-`0x01FF`
reserved for image and depth descriptors (section 12); `0x8000`-`0xFFFF` for local
experiments, never in a release.

### 6.1 Records

`f32x16` is a 4x4 matrix as 16 floats in **column-major** order, exactly simd's memory
order without padding: `columns.0.x, columns.0.y, columns.0.z, columns.0.w, columns.1.x, ...,
columns.3.w`. It acts on column vectors; the translation is in elements 12, 13, 14.
`f32x9` is a 3x3 matrix, column-major (`columns.0.x, .y, .z, columns.1.x, ...`). Offsets are
within the record value.

**`0x0001` HELLO_INFO** (12 bytes), in HELLO:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 1 | min_version: lowest protocol version the phone speaks (1) |
| 1 | 1 | max_version: highest (1); MUST be >= min_version >= 1 |
| 2 | 2 | max_datagram: largest datagram the phone accepts, u16, at least 1200 |
| 4 | 4 | capabilities, u32 bits: 0 = LIGHT records will be sent, 1 = GRAVITY records will be sent, 2 = depth data available (reserved), 3 = eye crops available (reserved); others zero |
| 8 | 2 | nominal_fps: frame rate of the ARKit video format, u16 (0 = unknown) |
| 10 | 1 | world_alignment: the session's `ARConfiguration.worldAlignment`: 0 gravity, 1 gravityAndHeading, 2 camera |
| 11 | 1 | reserved |

**`0x0002` APP_VERSION** (string), in HELLO and WELCOME: the sender's app version, for
example `1.0 (3)`. Optional.

**`0x0003` DEVICE_MODEL** (string), in HELLO: the hardware model identifier from
`utsname.machine` (for example `iPhone18,1`). Optional. It MUST NOT be the user-assigned device
name (`UIDevice.current.name`), which often contains a person's name.

**`0x0004` OS_VERSION** (string), in HELLO: for example `26.1`. Optional.

**`0x0005` WELCOME_INFO** (12 bytes), in WELCOME:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 1 | version: the protocol version of this session (1), nonzero |
| 1 | 1 | reserved |
| 2 | 2 | max_datagram: largest datagram the PC accepts, at least 1200 |
| 4 | 2 | status_interval_ms: the PC sends STATUS at least this often, 100 to 5000 |
| 6 | 2 | session_timeout_ms: either side ends the session after this long without hearing from the other; at least 2 x status_interval_ms, at most 60000 |
| 8 | 4 | requested_features: capability bits the PC asks for (only the reserved bits 2 and 3 need asking; 0 in version 1) |

**`0x0006` BYE_INFO** (4 bytes), in BYE: byte 0 = reason: 0 unspecified, 1 stopped by the
user, 2 the PC stopped listening, 3 replaced by a newer session, 4 the pairing was removed;
bytes 1 to 3 reserved. Unknown reasons are treated as 0.

**`0x0010` PHONE_CLOCK** (24 bytes), in HELLO and FRAME:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | send_ns: phone time when this packet was sent, u64 nanoseconds of the clock `ARFrame.timestamp` uses (section 9); never 0 |
| 8 | 8 | echo_pc_ns: `pc_ns` of the newest WELCOME or STATUS received in this session, or 0 if none yet |
| 16 | 8 | echo_hold_ns: phone time from receiving that WELCOME or STATUS to send_ns; 0 when echo_pc_ns is 0 |

**`0x0011` PC_CLOCK** (24 bytes), in WELCOME and STATUS:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | pc_ns: PC time when this packet was sent, u64 nanoseconds of a PC monotonic clock with any origin; never 0 |
| 8 | 8 | echo_phone_ns: send_ns of the newest HELLO or FRAME accepted in this session |
| 16 | 8 | echo_hold_ns: PC time from receiving that packet to pc_ns |

**`0x0012` PC_STATUS** (16 bytes), in WELCOME and STATUS:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 1 | state: 0 connected (frames arrive but are not used right now), 1 live (frames drive the gaze estimate), 2 calibrating; unknown values are shown as connected |
| 1 | 3 | reserved |
| 4 | 4 | frames_received: FRAMEs accepted in this session, u32 (wraps) |
| 8 | 8 | last_frame_counter: counter of the newest FRAME accepted, u64 (0 if none) |

**`0x0020` FRAME_STATE** (12 bytes), in FRAME:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | capture_ns: `ARFrame.timestamp` in nanoseconds, u64 (`UInt64((timestamp * 1e9).rounded())`); never 0 |
| 8 | 1 | flags: bit 0 = `ARFaceAnchor.isTracked`; other bits reserved |
| 9 | 1 | camera_tracking: `ARCamera.trackingState`: 0 notAvailable, 1 limited, 2 normal |
| 10 | 1 | tracking_reason: when limited: 0 none, 1 initializing, 2 relocalizing, 3 excessiveMotion, 4 insufficientFeatures, 255 another reason |
| 11 | 1 | reserved |

**`0x0021` FACE_POSE** (`f32x16`, 64 bytes), in FRAME: the face anchor in **ARKit camera
space** (section 10): `inverse(frame.camera.transform) * faceAnchor.transform`. Meters.

**`0x0022` EYES** (140 bytes), in FRAME:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 64 | `faceAnchor.leftEyeTransform`, `f32x16`, face space |
| 64 | 64 | `faceAnchor.rightEyeTransform`, `f32x16`, face space |
| 128 | 12 | `faceAnchor.lookAtPoint`, 3 x f32, face space |

**`0x0023` BLENDSHAPES** (4 + 4 x count bytes), in FRAME: byte 0 = count (52 in version 1,
at least 52), bytes 1 to 3 reserved, then `count` f32 values in this order (the order of
Apple's `ARFaceAnchor.BlendShapeLocation` documentation). Version 1 receivers read the first
52 and ignore any further ones (which must still be finite). A coefficient ARKit does not
provide in a frame is sent as 0.

| # | Name | # | Name | # | Name | # | Name |
|---:|---|---:|---|---:|---|---:|---|
| 0 | eyeBlinkLeft | 13 | eyeWideRight | 26 | mouthFrownRight | 39 | mouthUpperUpLeft |
| 1 | eyeLookDownLeft | 14 | jawForward | 27 | mouthDimpleLeft | 40 | mouthUpperUpRight |
| 2 | eyeLookInLeft | 15 | jawLeft | 28 | mouthDimpleRight | 41 | browDownLeft |
| 3 | eyeLookOutLeft | 16 | jawRight | 29 | mouthStretchLeft | 42 | browDownRight |
| 4 | eyeLookUpLeft | 17 | jawOpen | 30 | mouthStretchRight | 43 | browInnerUp |
| 5 | eyeSquintLeft | 18 | mouthClose | 31 | mouthRollLower | 44 | browOuterUpLeft |
| 6 | eyeWideLeft | 19 | mouthFunnel | 32 | mouthRollUpper | 45 | browOuterUpRight |
| 7 | eyeBlinkRight | 20 | mouthPucker | 33 | mouthShrugLower | 46 | cheekPuff |
| 8 | eyeLookDownRight | 21 | mouthLeft | 34 | mouthShrugUpper | 47 | cheekSquintLeft |
| 9 | eyeLookInRight | 22 | mouthRight | 35 | mouthPressLeft | 48 | cheekSquintRight |
| 10 | eyeLookOutRight | 23 | mouthSmileLeft | 36 | mouthPressRight | 49 | noseSneerLeft |
| 11 | eyeLookUpRight | 24 | mouthSmileRight | 37 | mouthLowerDownLeft | 50 | noseSneerRight |
| 12 | eyeSquintRight | 25 | mouthFrownLeft | 38 | mouthLowerDownRight | 51 | tongueOut |

The names are the Swift static members of `ARFaceAnchor.BlendShapeLocation`; look them up by
member, never by raw string value. Values are sent as ARKit gives them (documented 0 to 1);
receivers clamp to 0..1 when using them.

**`0x0024` CAMERA** (116 bytes), in FRAME:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 36 | `frame.camera.intrinsics`, `f32x9` column-major: `fx, 0, 0, 0, fy, 0, px, py, 1`, pixels |
| 36 | 4 | image width: `frame.camera.imageResolution.width`, u32 pixels, 1 to 16384 |
| 40 | 4 | image height, u32 pixels, 1 to 16384 |
| 44 | 4 | `frame.camera.exposureDuration`, f32 seconds |
| 48 | 4 | `frame.camera.exposureOffset`, f32 |
| 52 | 64 | `frame.camera.transform`, `f32x16`: the camera in ARKit world space. Diagnostic only; it depends on the session's world alignment. Gaze uses FACE_POSE. |

**`0x0025` LIGHT** (24 bytes), in FRAME, when `frame.lightEstimate` is an
`ARDirectionalLightEstimate`:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | `ambientIntensity`, f32 lumens |
| 4 | 4 | `ambientColorTemperature`, f32 kelvin |
| 8 | 12 | `primaryLightDirection`, 3 x f32 (coordinate space not documented) |
| 20 | 4 | `primaryLightIntensity`, f32 lumens |

**`0x0026` GRAVITY** (12 bytes), in FRAME: gravity in **ARKit camera space**, 3 x f32, in g
(length about 1), from Core Motion (section 10.4).

## 7. Messages

Required records MUST be present; optional ones MAY be.

| Type | Required | Optional |
|---|---|---|
| HELLO | HELLO_INFO, PHONE_CLOCK | APP_VERSION, DEVICE_MODEL, OS_VERSION |
| WELCOME | WELCOME_INFO, PC_CLOCK, PC_STATUS | APP_VERSION |
| STATUS | PC_CLOCK, PC_STATUS | |
| BYE | BYE_INFO | |
| FRAME | PHONE_CLOCK, FRAME_STATE, CAMERA | FACE_POSE + EYES + BLENDSHAPES (all three or none), LIGHT, GRAVITY |

FRAME rules:

- FACE_POSE, EYES and BLENDSHAPES are present exactly when ARKit has a face anchor in the
  frame (take the first `ARFaceAnchor` in `frame.anchors`; the session tracks one face). Only
  one or two of them makes the body invalid.
- The `isTracked` flag set without the face records makes the body invalid. A face anchor
  with `isTracked` false is still sent, flagged untracked; receivers do not use its values
  for gaze.
- LIGHT is sent when available and HELLO_INFO said so; GRAVITY SHOULD be sent in every
  frame once Core Motion delivers it.

## 8. Session lifecycle

Timers below are those of WELCOME_INFO; the PC sends 500 ms status interval and 3000 ms
session timeout in version 1.

### 8.1 Phone

1. **Idle** until the user starts streaming (and the phone has a pairing).
2. **Searching.** Draw a new phone session ID. Send a HELLO to every address of the pairing
   (each HELLO with the next hello counter), then again every 1 s. Stop after 5 minutes
   without an answer and tell the user the PC was not found. Rate: at most 4 HELLOs per
   second in total.
3. On the **first valid WELCOME** for this phone session ID: derive the session keys from its
   `pc_session`, open it with pc_to_phone, and on success remember the PC session ID and the
   address it came from. Ignore WELCOMEs that carry a different PC session ID afterwards.
   WELCOME_INFO.version MUST be a version the phone speaks (1); otherwise ignore the WELCOME.
   Stop sending HELLOs. Show "connected".
4. **Streaming.** For every ARKit frame, send one FRAME to that address. FRAMEs MAY be sent
   before ARKit finds a face (without face records).
5. **Liveness.** If no valid WELCOME or STATUS arrives for `session_timeout_ms`, the session
   is over: stop sending FRAMEs, show "PC not responding", and go back to step 2 with a new
   phone session ID.
6. On a valid **BYE** from the PC: stop at once. Reason 2 (PC stopped listening): show it and
   go back to step 2 (new session; the PC answers when it listens again). Reason 3: go back to
   step 2. Reason 4: delete the pairing and go to idle.
7. When the user stops streaming, the app goes to the background, or the ARKit session is
   interrupted: send one BYE (reason 1) and go to idle (or step 2 on resume).

### 8.2 PC

- **Socket.** Open the UDP socket only while the phone input is on and tracking or
  calibration needs it; close it otherwise. Before closing, send BYE (reason 2) to an active
  session.
- **HELLO** (authenticated): if its phone session ID is already known, answer with a new
  WELCOME for the existing session (same PC session ID, next counter). Otherwise, if no
  session is active, or the active session has had no valid FRAME for 1000 ms, create a
  pending session: draw a PC session ID, derive the keys, answer with WELCOME. Otherwise
  ignore it (the phone keeps retrying).
- **One sender.** At most one session is active. Sessions that were welcomed but have not
  sent a FRAME yet are pending: at most 4, the oldest is dropped, and each expires after
  `session_timeout_ms`. A pending session becomes active with its first valid FRAME, and only
  then does the previously active session end (the PC MAY send it BYE reason 3). So a
  replayed HELLO, which can produce a pending session but never a FRAME, cannot end a live
  session.
- **FRAME**: accepted only for a session this process created (the session IDs are
  visible on the wire, so knowing how to derive the keys is not enough).
- **STATUS** every `status_interval_ms` while a session is active, to the source address of
  its newest authenticated packet.
- **Timeout.** No valid FRAME for `session_timeout_ms`: drop the session silently and report
  the phone as gone. The PC never switches to another input on its own.
- **Rate limits.** At most 20 HELLO decryptions per second (key derivation costs more than a
  normal packet), at most 1 WELCOME per 250 ms per phone session, at most 8 WELCOMEs per
  second in total. Logging of dropped packets is rate-limited.

## 9. Clock

Phone times are nanoseconds of the clock that `ARFrame.timestamp` is on. On iOS that is the
host time clock that also drives `CACurrentMediaTime()` and `ProcessInfo.systemUptime`
(seconds since boot, not counting sleep) — this is how ARKit is generally used but **not
stated in Apple's documentation**; see section 11. The phone MUST take `send_ns` from the same
clock, for example `UInt64((CACurrentMediaTime() * 1e9).rounded())` just before sending.

The PC estimates the offset between the clocks from one round trip, as NTP does (RFC 5905
section 8). A FRAME (or HELLO) whose PHONE_CLOCK has `echo_pc_ns != 0` gives four times:

- t1 = `echo_pc_ns` (PC clock): the PC sent a WELCOME or STATUS;
- t2 = `send_ns - echo_hold_ns` (phone clock): the phone received it;
- t3 = `send_ns` (phone clock): the phone sent this packet;
- t4 = arrival time of this packet (PC clock).

`offset = ((t2 - t1) + (t3 - t4)) / 2` is phone time minus PC time, and
`delay = (t4 - t1) - (t3 - t2)` is the round-trip network delay. The error of the offset is
at most `delay / 2`. The PC keeps the sample with the smallest delay among the last 10 s and
converts a capture time to its own clock as `capture_ns - offset`. Samples with a negative
delay or `echo_hold_ns > send_ns` are discarded.

Sanity check on the PC: `send_ns - capture_ns` is the phone's own processing latency and
SHOULD be 0 to 1 s. If it is outside that, the phone's two times are not on one clock and the
PC uses arrival times instead of capture times for that session (and logs it once).

The phone MAY compute the same from PC_CLOCK to show the round-trip time.

## 10. Coordinate frames and orientation

### 10.1 ARKit camera space (the frame the PC works in)

ARKit defines camera space as fixed to the device, independent of how the device is held
(Apple, `ARCamera.transform`):

- **x** points along the long axis of the device, from the front camera toward the opposite
  end (Apple says "toward the Home button"; on iPhones without one, toward the bottom edge with
  the USB-C port);
- **y** points up when the device is in `UIDeviceOrientation.landscapeLeft` (on its side
  with the front camera on the left);
- **z** points out of the screen, toward the user;
- right-handed, meters.

So the user's face, in front of the screen, is at **positive z**. With the phone upright in
portrait, x points down and y points to the user's right. A face looking straight at an
upright portrait phone therefore has a FACE_POSE rotation with columns about (0, -1, 0),
(-1, 0, 0), (0, 0, -1): face x (the face's left) along -y, face y (up) along -x, face z
(toward the phone) along -z. This follows from the documented axes; the on-device check in
section 15.6 confirms it.

Because this frame is fixed to the phone, everything the PC uses for gaze is expressed in it
or relative to it, and **nothing depends on gravity or on how the phone is held**:

- FACE_POSE is the face in camera space;
- the eyes and lookAtPoint are in face space; the PC composes them with FACE_POSE
  (`FACE_POSE * leftEyeTransform`, `FACE_POSE * (lookAtPoint, 1)`);
- the phone computes FACE_POSE itself (`inverse(camera.transform) * anchor.transform`), so
  the session's world frame (which is gravity-aligned by default) never enters the gaze data.

The iOS app MUST compute FACE_POSE in this order (Swift: `simd_mul(simd_inverse(frame.camera.transform), anchor.transform)`, or `frame.camera.transform.inverse * anchor.transform`).

### 10.2 Face space

From Apple's `ARFaceAnchor` documentation: origin behind the centre of the face, meters,
right-handed; **+x points to the face's own left** (the viewer's right), **+y up** relative to
the face, **+z out of the face** toward the viewer.

`leftEyeTransform` is the face's own left eye. Its translation is the centre of the eyeball
relative to the face anchor; its **+z axis points from the centre of the eyeball toward the
pupil** (the gaze direction is the third column); rotation about x moves the pupil up or down;
the eye does not rotate about z. `lookAtPoint` is a point in face space the eyes are estimated
to focus on; looking to the left gives a positive x.

### 10.3 Orientation

The phone may stand in portrait, upside-down portrait, or landscape either way. The PC still
needs to know how it stands, to notice that it was turned after calibrating (a calibration
belongs to one placement) and to relate camera space to the screen. The phone reports this as
the **GRAVITY** record: the gravity vector in ARKit camera space. The PC derives a coarse
orientation from the axis that holds at least 0.8 of gravity's length:

| Gravity in camera space | Orientation (vector name) | Front camera |
|---|---|---|
| +x | `portrait` | at the top |
| -x | `portrait_upside_down` | at the bottom |
| -y | `landscape_camera_left` | on the left (`UIDeviceOrientation.landscapeLeft`) |
| +y | `landscape_camera_right` | on the right (`UIDeviceOrientation.landscapeRight`) |
| -z | `face_up` | lying flat, screen up |
| +z | `face_down` | lying flat, screen down |

No axis above 0.8: orientation unknown (tilted between two).

### 10.4 Gravity from Core Motion

Core Motion's `CMDeviceMotion.gravity` is in the device frame: **x to the right and y toward
the top in portrait, z out of the screen**, in g. ARKit camera space is that frame rotated
about z, so:

```
camera.x = -gravity.y
camera.y =  gravity.x
camera.z =  gravity.z
```

(Upright portrait: Core Motion gives (0, -1, 0); camera space (1, 0, 0), `portrait`.) Write
`+ 0` to each component, or otherwise avoid sending negative zero; it is harmless but makes
byte-exact comparisons fail. Use `CMMotionManager.startDeviceMotionUpdates` at 30 to 60 Hz and
send the latest value with each FRAME.

The Core Motion axis directions come from Apple's diagrams, not from text; the app's on-device
check (section 15.6) confirms them.

### 10.5 Intrinsics and the camera image

`intrinsics` and `imageResolution` describe `frame.capturedImage` in the sensor's native
orientation (landscape, longer side as width), independent of how the device is held. They are
sent for later use (eye image crops, section 12); version 1 gaze does not need them.

## 11. What the ARKit documentation confirms

Checked against Apple's developer documentation (the pages named below). "Confirmed" means
stated there in words; everything else is an assumption the on-device checks in section 15.6
must confirm before accuracy work relies on it.

| Fact | Status | Source |
|---|---|---|
| Face space: meters, origin behind the face, +x to the face's left (viewer's right), +y up, +z toward the viewer, right-handed | Confirmed | `ARFaceAnchor` |
| `transform` is the anchor in world space (position, orientation and scale) | Confirmed | `ARAnchor.transform` |
| Eye transforms: translation is the eyeball centre relative to the anchor; +z toward the pupil; no roll; "left" is the face's left eye; iOS 12+ | Confirmed | `ARFaceAnchor.leftEyeTransform` |
| `lookAtPoint` is in face space; looking left gives +x; iOS 12+ | Confirmed | `ARFaceAnchor.lookAtPoint` |
| `lookAtPoint` units (presumably meters) | Not stated | |
| Camera space: x along the long axis from the front camera toward the Home button, y up in landscapeLeft, z out of the screen | Confirmed (one page) | `ARCamera.transform` |
| Camera space handedness | Not stated; right-handed assumed (ARKit world space is stated right-handed) | `ARCamera.transform` |
| 52 blendshape names and grouping; 0.0 neutral to 1.0 maximum | Confirmed | `ARFaceAnchor.BlendShapeLocation` |
| Whether "Left" in blendshape names means the face's own left | Not stated (it does for the eye transforms) | |
| `ARFrame.timestamp` is seconds (`TimeInterval`) | Confirmed | `ARFrame.timestamp` |
| Which clock `ARFrame.timestamp` uses | **Not stated**; assumed the host time clock of `CACurrentMediaTime()` | |
| `isTracked`: when false the transform is not guaranteed to match the face | Confirmed (generic `ARTrackable` text) | `ARTrackable.isTracked` |
| Tracking states notAvailable, limited(reason), normal; reasons initializing, relocalizing, excessiveMotion, insufficientFeatures | Confirmed | `ARCamera.TrackingState.Reason` |
| Intrinsics: fx, fy, px, py in pixels, origin at the centre of the top-left pixel | Confirmed | `ARCamera.intrinsics` |
| Intrinsics refer to `capturedImage` in sensor orientation | Not stated; standard | |
| Light estimate in face tracking is an `ARDirectionalLightEstimate`; intensities in lumens, temperature in kelvin | Confirmed | `ARFaceTrackingConfiguration`, `ARLightEstimate`, `ARDirectionalLightEstimate` |
| Coordinate space of `primaryLightDirection` | Not stated | |
| World alignment cases gravity, gravityAndHeading, camera | Confirmed; which ones a face-tracking session honours is not stated | `ARConfiguration.WorldAlignment` |
| Face tracking needs a TrueDepth camera (iOS 13 and earlier) or the Neural Engine (iOS 14 and later); check `ARFaceTrackingConfiguration.isSupported` | Confirmed | `ARFaceTrackingConfiguration` |
| ARKit offers no per-value confidence for face, eye or blendshape values; the only quality signals are `isTracked`, the camera tracking state, the light estimate and exposure | No such API in the pages read | |
| Whether ARKit measures the eyes or infers them from the face | Not stated | |
| `CMDeviceMotion.gravity`: device frame, units of g | Confirmed that it is in the device frame; axis directions are from Apple's diagrams only | `CMDeviceMotion.gravity`, Core Motion guide |
| CryptoKit HKDF is RFC 5869, iOS 14+ | Confirmed | `CryptoKit.HKDF` |

## 12. Extending the protocol

- **Compatible additions** (version stays 1): new records with new tags; new fields
  appended to existing records; new capability bits; new BYE reasons, PC states and tracking
  reasons (receivers treat unknown values as "unspecified"/"other").
- **Eye image crops and depth** (not in version 1; nothing is sent). The plan, so that it
  does not break version 1:
  - the phone announces the ability with HELLO_INFO capability bits 2 (depth) and 3 (eye
    crops); the PC asks for it with the same bits in WELCOME_INFO `requested_features`; the
    phone never sends such data unasked;
  - the data travels in a new packet type (reserved: `0x11` MEDIA_CHUNK), sealed with
    phone_to_pc and sharing its counter, each chunk at most 1200 bytes; a version 1 PC never
    requests it and would drop the type at step 3 anyway;
  - a FRAME announces the media of that frame with a descriptor record in the reserved
    range `0x0100`-`0x01FF` (frame reference, size, encoding, crop rectangle in
    `capturedImage` pixels), which version 1 receivers skip.
- **Incompatible changes** (header, cryptography, required records) get a new header
  version; the pairing string's `v` lists the versions a PC speaks and the phone picks the
  highest common one. A PC drops versions it does not speak.

## 13. Security considerations

What the design gives, against someone else on the same network who does not have the
pairing key:

- They cannot read any value (AES-256-GCM), inject or change a packet (the tag covers the
  header and body), or replay packets within a session (replay window) or across sessions
  (the PC accepts data only for PC session IDs it has just issued).
- The PC never answers a packet that did not authenticate, so it cannot be used to reflect
  or amplify traffic, and scanning the port shows nothing. A recorded HELLO replayed later does
  authenticate and gets one WELCOME (rate-limited), which is useless without the key and
  cannot displace a live session (section 8.2).
- No counter or nonce state needs to survive a restart (section 4.3).

What it does not give:

- **No forward secrecy.** Anyone who later obtains the pairing key can decrypt recorded
  traffic. (A later version could add an ephemeral P-256 key agreement, which both CNG and
  CryptoKit offer.)
- **Metadata is visible:** that a phone talks to the PC, packet sizes and timing (which show
  when a face is tracked), the key ID (which links sessions of one pairing) and the session
  IDs.
- **Denial of service:** anyone on the network can flood the port or drop packets. The PC
  bounds the work per packet and the rate of expensive steps (section 8.2).
- **The QR code is the key.** Anyone who sees it (or the pairing code), including viewers of
  a screen share, can pair. The PC must show it only in its settings window, hidden until the
  user asks for it, with a warning not to show it while sharing the screen, and never on the
  overlay. Pairing again replaces the key.
- The phone sends face measurements (head pose, eye pose, facial expression coefficients) over
  the local network. They are encrypted, but they are personal data: the PC uses them only in
  memory, and saves them only when the user has turned on raw recording.

## 14. Test vectors

[`phone-protocol-vectors.txt`](phone-protocol-vectors.txt) holds, in a simple line format
described at its top:

- published known-answer tests for SHA-256, HMAC-SHA-256, HKDF-SHA-256 and AES-256-GCM, to
  check the platform bindings;
- a pairing key, its key ID, checksum, pairing code (plain, grouped, and as typed with
  look-alike digits) and pairing string, plus pairing strings that must be refused;
- the three keys of a session with fixed session IDs;
- complete datagrams of every message type with their headers, nonces, plaintext bodies and
  decoded fields;
- datagrams that must be dropped, each with the stage that drops it, and one unusual but
  valid FRAME (records out of order, unknown records, a longer record);
- a replay-window sequence, a clock calculation, the FACE_POSE computation and the gravity to
  orientation mapping.

An implementation is expected to: reproduce every derived value; encode each message from
its fields to exactly the given `body`, and seal it to exactly the given `packet`; decode each
`packet` to the given fields; and reject each reject vector at the given stage.

The vectors were produced by the Windows implementation from its reading of this document.
They prove that two implementations agree, not that the ARKit values mean what section 11
assumes; that needs the on-device checks below.

## 15. Notes for the iOS app

### 15.1 Platform

- Target: iPhone with Face ID (TrueDepth), for example iPhone 17 Pro; iOS 17 or later is
  sufficient for everything here (CryptoKit HKDF needs iOS 14).
- Frameworks: ARKit, CryptoKit, Network, CoreMotion, AVFoundation (QR scanning), Security
  (Keychain). No third-party code is needed.
- `Info.plist`: `NSCameraUsageDescription` (face tracking and QR scanning) and
  `NSLocalNetworkUsageDescription` (iOS asks the user the first time the app sends to the
  LAN; until the user allows it, sends fail). No `NSBonjourServices` (no Bonjour), no
  multicast entitlement.
- Apple requires an app that uses face tracking to have a privacy policy describing how face
  data is used.

### 15.2 ARKit session

- `ARFaceTrackingConfiguration`, check `isSupported`. `maximumNumberOfTrackedFaces = 1`,
  `isLightEstimationEnabled = true`, `isWorldTrackingEnabled = false`, default
  `worldAlignment` (report it in HELLO_INFO). Pick the video format with the highest frame
  rate (`supportedVideoFormats`), report it as `nominal_fps`.
- Build and send a FRAME from `session(_:didUpdate:)` (`ARSessionDelegate`), on the delegate
  queue, without holding on to the `ARFrame` (holding frames stalls ARKit).
- Keep the screen awake while streaming (`UIApplication.shared.isIdleTimerDisabled = true`)
  and stop streaming when the app leaves the foreground (ARKit stops there).
- The UI may rotate freely: camera space, FACE_POSE and GRAVITY do not depend on the interface
  orientation.

### 15.3 Networking (Network framework)

- One `NWConnection(host:port:using: .udp)` per candidate address while searching; after the
  first valid WELCOME keep only the connection it arrived on and cancel the others.
- Before connecting, check every address against section 2 (the pairing string parser already
  does this; check again if addresses ever come from anywhere else).
- Do not set `requiredInterfaceType` to cellular, and refuse to send over an interface that is
  not Wi-Fi or wired Ethernet (`NWPath.usesInterfaceType`); the addresses are private anyway.
- Receive with `receiveMessage`; drop anything that fails section 5.1, silently.

### 15.4 Cryptography in Swift

```swift
import CryptoKit

func hkdf(_ ikm: Data, salt: Data, info: String, count: Int) -> SymmetricKey {
    HKDF<SHA256>.deriveKey(inputKeyMaterial: SymmetricKey(data: ikm),
                           salt: salt, info: Data(info.utf8), outputByteCount: count)
}

func nonce(_ counter: UInt64) -> AES.GCM.Nonce {
    var bytes = withUnsafeBytes(of: counter.littleEndian) { Data($0) }
    bytes.append(contentsOf: [0, 0, 0, 0])
    return try! AES.GCM.Nonce(data: bytes)   // 12 bytes, cannot fail
}

func seal(_ body: Data, header: Data, key: SymmetricKey, counter: UInt64) throws -> Data {
    let box = try AES.GCM.seal(body, using: key, nonce: nonce(counter), authenticating: header)
    return header + box.ciphertext + box.tag
}

func open(_ datagram: Data, key: SymmetricKey, counter: UInt64) throws -> Data {
    let header = datagram.prefix(56)
    let rest = datagram.dropFirst(56)
    let box = try AES.GCM.SealedBox(nonce: nonce(counter),
                                    ciphertext: rest.dropLast(16), tag: rest.suffix(16))
    return try AES.GCM.open(box, using: key, authenticating: header)
}
```

`Data` slices keep their parent's indices: copy into a fresh `Data` before indexing with
integer offsets. Random bytes: `SecRandomCopyBytes(kSecRandomDefault, 16, &bytes)` and check
that it returns `errSecSuccess`.

### 15.5 Encoding details

- Little-endian everywhere: `withUnsafeBytes(of: value.littleEndian)`; floats as
  `value.bitPattern.littleEndian`.
- `simd_float4x4`: write `columns.0.x, columns.0.y, columns.0.z, columns.0.w, columns.1.x,
  ...`. `simd_float3x3` (intrinsics): 9 values, `columns.0.x ... columns.2.z`, no padding
  (in memory each column is padded to 16 bytes, so do not copy the raw bytes).
- Time: `UInt64((seconds * 1e9).rounded())`.
- Records in ascending tag order. Check every float is finite before sending; if ARKit ever
  gives a non-finite value, do not send a body the PC rejects: leave an optional record out
  (for the face records, all three, with `isTracked` cleared). CAMERA is required in every
  FRAME, so send 0 for each of its non-finite values instead.

### 15.6 On-device checks (the ARKit assumptions)

A debug screen in the app should let the developer confirm the assumptions of section 11 once
on the real phone:

1. **Clock:** in `session(_:didUpdate:)`, `CACurrentMediaTime() - frame.timestamp` should be a
   small positive number (a few to a few tens of milliseconds). If it is not, find the clock
   ARKit uses and take `send_ns` from it.
2. **Camera axes:** phone upright in portrait, face centred, about 40 cm away. FACE_POSE
   translation z should be about +0.4 and decrease when you move closer. Raise your head
   toward the top of the phone: translation x decreases (x points toward the bottom edge).
   Move your head to your own right: translation y increases. Looking straight at the phone,
   the rotation columns are about (0, -1, 0), (-1, 0, 0), (0, 0, -1) (section 10.1).
3. **Gravity:** upright portrait gives camera gravity about (1, 0, 0); lying flat screen up
   about (0, 0, -1); front camera on the left about (0, -1, 0).
4. **Eyes:** look at the phone's top edge, then its bottom edge: the x component of each
   eye's gaze direction in camera space (the third column of `FACE_POSE * eye`) should be
   larger for the bottom edge than for the top edge, and the gaze direction should point
   roughly along -z (toward the phone).
5. **Blendshape sides:** close only your own left eye: note whether `eyeBlinkLeft` or
   `eyeBlinkRight` rises, and record the result in the app's notes and here.

If a check shows different signs or axes than this document assumes (for example FACE_POSE
translation z near -0.4), do not correct it in the app: keep sending the matrices exactly as
section 10.1 computes them, record what was measured, and report it so that sections 10 and 11
can be fixed. The PC MUST NOT reject or ignore a face because of the sign of its position.

## 16. Notes for the Windows side

- CNG pseudo-handles need Windows 10 or later; the `gaze-phone` crate wraps them.
- Listening on a UDP port makes Windows Defender Firewall ask whether to allow the app on
  private and public networks the first time. The user allows private networks only.
- The PC binds the socket only while the phone input is on and needed, sends nothing until an
  authenticated HELLO arrives, and drops non-local sources first (section 5.1).
- Replies must leave from the address the phone sent to (section 2). A socket bound to the
  wildcard address normally does this on a single-subnet LAN, because Windows picks the
  source address of the interface that reaches the phone; with several interfaces on one
  subnet, bind one socket per local address instead.
- A QR encoder is needed for the pairing screen; the workspace allows no extra crates, so it
  is written in the app (byte mode, error correction level M, versions up to 10).
