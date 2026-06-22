# capture on dstack (TDX) — built in P5

Mirror of `Recato/deploy/dstack/` but leaner: bot + runtime-api + redis only
(no postgres/gateway/dashboard — capture is stateless). Sealed `browser-data`
volume for the warmed Google profile. sha256-pinned images, `IN_TEE=true`,
dstack socket. Filled in during P5 (privacy hardening).
