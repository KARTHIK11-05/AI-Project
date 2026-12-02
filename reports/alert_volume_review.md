# Alert volume review

Window: 2026-11-25 07:51 to 2026-11-28 07:51 IST (3 days).
Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`.
Tickers watched (10): ADANIENT.NS, BHARTIARTL.NS, HDFCBANK.NS, ICICIBANK.NS, INFY.NS, ITC.NS, LT.NS, RELIANCE.NS, SBIN.NS, TCS.NS.

Limits (D65): at most 3 per ticker and 10 in all in any 24 hours. A story alerts when it is confirmed or developing and rated medium or higher.

**Within the limits.** 11 alerts in the window. The busiest 24 hours had 7 (limit 10); the most on one ticker in 24 hours was 3 (limit 3).

## Cycles

Cycles run: 114, from 2026-11-25 07:51 to 2026-11-27 15:52; longest gap between cycles: 0.5 h (the computer was off or asleep, or a cycle was skipped).
No cycle ran in the window's last 16.0 h (after 2026-11-27 15:52): the computer was off or asleep, so news in that time was not watched.
Feeds that failed: Business Standard in 1 cycles, Mint in 1 cycles, NSE in 2 cycles.
Cycles that failed as a whole: 0. Stories that failed: 0.
Alerts sent, by the cycle log: 11 (a story alerted again when its state rose counts each time; news_events keeps only its latest alert).

## Alerts per day

| Day (IST) | Alerts | By ticker |
| --- | ---: | --- |
| 2026-11-25 | 2 | LT.NS 1, RELIANCE.NS 1 |
| 2026-11-26 | 5 | HDFCBANK.NS 1, ICICIBANK.NS 1, INFY.NS 1, RELIANCE.NS 1, SBIN.NS 1 |
| 2026-11-27 | 4 | BHARTIARTL.NS 1, HDFCBANK.NS 2, ICICIBANK.NS 1 |
| 2026-11-28 | 0 | - |

## Alerts per ticker

| Ticker | Alerts | Most in 24 h |
| --- | ---: | ---: |
| ADANIENT.NS | 0 | 0 |
| BHARTIARTL.NS | 1 | 1 |
| HDFCBANK.NS | 3 | 3 |
| ICICIBANK.NS | 2 | 2 |
| INFY.NS | 1 | 1 |
| ITC.NS | 0 | 0 |
| LT.NS | 1 | 1 |
| RELIANCE.NS | 2 | 1 |
| SBIN.NS | 1 | 1 |
| TCS.NS | 0 | 0 |

## Alerts sent

| Event | Ticker | Sent (IST) | State | Severity | Headline | Review |
| --- | --- | --- | --- | --- | --- | --- |
| 5548ae39f1e434a4 | RELIANCE.NS | 2026-11-25 07:51 | developing | high | SC refuses I-T Dept's bid to reopen decades-old Reliance merger tax case | right |
| 066d2bd7c560973b | LT.NS | 2026-11-25 13:52 | developing | medium | L&T jumps over 2% on ₹2,500 crore battery storage project win in Gujarat | right |
| 34aa5e8a7ecd2aad | SBIN.NS | 2026-11-26 07:52 | developing | medium | Deutsche Bank, PNB ink pact to fund M&As | false: not about SBI: the story is Deutsche Bank and PNB funding M&As; SBI was only named in the feed's description (a mention-only link) |
| 1d44cf8cf446a008 | INFY.NS | 2026-11-26 11:22 | developing | medium | Rupee recovery spells margin pressure for IT; Infosys stands out: Jefferies | false: a broker's view (Jefferies on IT margins), not an event; filed as a macro shock |
| bf6d231ac9fdac09 | RELIANCE.NS | 2026-11-26 15:52 | confirmed | medium | Reliance Industries Limited | false: no content: Reliance's own NSE filing (the feed's headline is the filer, Reliance Industries Limited); the headline is only the company name, so the alert says nothing; its subject could not be checked (the filing was no longer on NSE, 404 on 1 Dec) |
| 3a8433ee29ec6ccd | ICICIBANK.NS | 2026-11-26 16:22 | developing | critical | SC asks HDFC, ICICI bank to grant prosecution sanction in subvention fraud | right |
| be9816e55bf81ea4 | HDFCBANK.NS | 2026-11-26 16:22 | developing | critical | SC asks HDFC, ICICI bank to grant prosecution sanction in subvention fraud | right |
| 09830924b6e99004 | ICICIBANK.NS | 2026-11-27 07:52 | developing | high | SC asks HDFC Bank, three others to ok staff prosecution | false: a repeat of 3a8433ee29ec6ccd: the same Supreme Court prosecution-sanction story the next day, reworded by another outlet, so not merged |
| a46f4ddfce23bc6d | HDFCBANK.NS | 2026-11-27 07:52 | developing | high | SC asks HDFC Bank, three others to ok staff prosecution | false: a repeat of be9816e55bf81ea4: the same Supreme Court prosecution-sanction story the next day, reworded by another outlet, so not merged |
| 29325a05b2e5b900 | HDFCBANK.NS | 2026-11-27 10:22 | developing | medium | HDFC Bank, SBI, 8 other stocks JPMorgan is bullish on as markets gear up to enter 2027. See full list | false: a broker's list (JPMorgan's 10 picks for 2027), not an event; filed as a macro shock |
| ccaa55d2d54cc1af | BHARTIARTL.NS | 2026-11-27 15:22 | confirmed | medium | Bharti Airtel Limited | false: immaterial: the filing (Reg 30) is a Rs 2.2 lakh DoT penalty for subscriber-verification lapses, not contested; the headline is only the company name, so the alert says nothing |

## Stories stored but not alerted

Stories published from 72 hours before the window opened (the oldest a cycle reads), by when they were first published.

| Event | Ticker | First seen (IST) | State | Why not alerted | Headline |
| --- | --- | --- | --- | --- | --- |
| 62b9589b13b3b986 | INFY.NS | 2026-11-23 10:07 | developing | severity low | Infosys Share Price Highlights: Infosys Stock Price History |
| 356306c96b87c996 | BHARTIARTL.NS | 2026-11-23 10:09 | developing | severity low | Bharti Airtel Share Price Highlights: Bharti Airtel Stock Price History |
| fcf08a27898f51e3 | TCS.NS | 2026-11-23 10:09 | developing | severity low | TCS Share Price Highlights: TCS Stock Price History |
| 60fa0419a6dd9998 | ITC.NS | 2026-11-23 10:13 | developing | severity low | ITC Share Price Highlights: ITC Stock Price History |
| 47ffc6a459b9a242 | HDFCBANK.NS | 2026-11-24 11:45 | developing | severity low | HDFC Bank, Reliance Industries among 10 stocks with highest DII holding in Q2. See full list |
| afdb2b31cfa13c55 | RELIANCE.NS | 2026-11-24 11:45 | developing | severity low | HDFC Bank, Reliance Industries among 10 stocks with highest DII holding in Q2. See full list |
| 710acff2a32e5641 | ITC.NS | 2026-11-24 16:00 | unconfirmed | unconfirmed | Slurrp Farm parent eyes majority stake sale at up to ₹2,000 crore valuation |
| c22aa02285a3f878 | ICICIBANK.NS | 2026-11-25 07:11 | developing | severity low | Stock Market Live Updates: Sensex zooms over 2,000 points, Nifty tops 25,900; HDFC, ICICI Bank rally 4% each |
| e3c68013c32c5c4e | ADANIENT.NS | 2026-11-25 07:47 | unconfirmed | unconfirmed | Top stocks to watch today: Tata Steel, Lenskart, Adani Enterprises, PhysicsWallah, Hindalco, ABB, and 9 others in focus |
| 2e216fdf39cf04a3 | HDFCBANK.NS | 2026-11-25 10:01 | developing | severity low | HDFC Bank Share Price Live Updates: HDFC Bank Stock Price History |
| 37c9933b5668cf49 | ITC.NS | 2026-11-25 10:01 | developing | severity low | ITC Share Price Live Updates: ITC Stock Price History |
| 5fe2996f1d11df9d | ICICIBANK.NS | 2026-11-25 10:01 | developing | severity low | ICICI Bank Share Price Live Updates: ICICI Bank Stock Price History |
| a4db2c27a8909da5 | INFY.NS | 2026-11-25 10:01 | developing | severity low | Infosys Share Price Live Updates: Infosys Bonus Updates |
| 73cd6f3f86fda6ba | BHARTIARTL.NS | 2026-11-25 10:02 | developing | severity low | Bharti Airtel Share Price Live Updates: Bharti Airtel Stock Price History |
| 4e93baa1bff6e4a1 | TCS.NS | 2026-11-25 10:03 | developing | severity low | TCS Share Price Live Updates: TCS Stock Price History |
| e25534188b6776b4 | HDFCBANK.NS | 2026-11-25 10:30 | unconfirmed | unconfirmed | Top Nifty Bank gainer today: HDFC Bank shares jump 4% as index soars 2%— Should you buy or book profit? Experts advice |
| 600963970b41ee3c | ICICIBANK.NS | 2026-11-25 10:57 | developing | severity low | ICICI Bank rallies 4%, hits all-time high; market cap nears ₹12 trillion |
| cbab6d75395819a2 | ICICIBANK.NS | 2026-11-25 11:09 | unconfirmed | unconfirmed | HDFC Bank vs ICICI Bank vs Axis Bank shares: Best banking stock to buy amid Bank Nifty bull run? What market experts say |
| e2df9d7ecc594d07 | HDFCBANK.NS | 2026-11-25 11:09 | unconfirmed | unconfirmed | HDFC Bank vs ICICI Bank vs Axis Bank shares: Best banking stock to buy amid Bank Nifty bull run? What market experts say |
| 578bb0fd625f25a5 | LT.NS | 2026-11-25 11:21 | confirmed | severity low | Larsen & Toubro Limited |
| f2268f793f317b4e | RELIANCE.NS | 2026-11-25 13:09 | unconfirmed | unconfirmed | Jio Financial Services vs Reliance vs Jio Platforms shares: Which Mukesh Ambani's stock to buy amid Dalal Street rally? |
| ffbe2f17ad6010d1 | ICICIBANK.NS | 2026-11-25 13:53 | confirmed | severity low | ICICI Bank Limited |
| e79775a5a37e2236 | INFY.NS | 2026-11-25 15:00 | confirmed | severity low | Infosys Limited |
| a81fd5ef07c79207 | HDFCBANK.NS | 2026-11-25 15:27 | confirmed | severity low | HDFC Bank Limited |
| 2f6adf8747ffd2aa | BHARTIARTL.NS | 2026-11-25 22:27 | developing | severity low | Bharti Airtel to invest ₹1,200 crore in three data centres in Assam |
| 16655ca6d4c7dfac | BHARTIARTL.NS | 2026-11-26 08:21 | unconfirmed | unconfirmed | Top stocks to watch today: Bharti Airtel, HDFC Bank, LG Electronics, Lupin, Alembic Pharma, KSB and 7 others in focus |
| 2018022bf09dad69 | HDFCBANK.NS | 2026-11-26 08:21 | unconfirmed | unconfirmed | Top stocks to watch today: Bharti Airtel, HDFC Bank, LG Electronics, Lupin, Alembic Pharma, KSB and 7 others in focus |
| a77eb4eb16f605c4 | TCS.NS | 2026-11-26 10:04 | developing | severity low | TCS Share Price Live Updates: TCS Stock Price History |
| 04a55f97d719a2d6 | ICICIBANK.NS | 2026-11-26 10:05 | developing | severity low | ICICI Bank Share Price Live Updates: ICICI Bank Stock Price History |
| c36214b3dd79cd42 | INFY.NS | 2026-11-26 10:05 | developing | severity low | Infosys Share Price Live Updates: Infosys Stock Price History |
| 9e08a879272c5d80 | BHARTIARTL.NS | 2026-11-26 10:06 | developing | severity low | Bharti Airtel Share Price Live Updates: Bharti Airtel Stock Price History |
| 5ac0940e4302b5ea | ICICIBANK.NS | 2026-11-26 10:06 | developing | severity low | Eternal, Adani Enterprises among 10 stocks with highest FII buying in Q2. How many do you have? |
| 8cca4a5aca88bfdb | ADANIENT.NS | 2026-11-26 10:06 | developing | severity low | Eternal, Adani Enterprises among 10 stocks with highest FII buying in Q2. How many do you have? |
| cdee5b5e859d0929 | ITC.NS | 2026-11-26 10:07 | developing | severity low | ITC Share Price Live Updates: ITC Stock Price History |
| 25343b73c4e7a811 | ADANIENT.NS | 2026-11-26 10:22 | developing | severity low | Adani Enterprises, Adani Power planning public bond sale to raise ₹2,000 cr |
| 4622dc85926011b6 | TCS.NS | 2026-11-26 11:44 | unconfirmed | unconfirmed | TCS, Wipro, Infosys to HCL Tech shares: Why are Indian IT stocks skyrocketing despite Trump's tariffs threat? Explained |
| ece2141964ce4d98 | INFY.NS | 2026-11-26 11:44 | unconfirmed | unconfirmed | TCS, Wipro, Infosys to HCL Tech shares: Why are Indian IT stocks skyrocketing despite Trump's tariffs threat? Explained |
| 6d784a91168f994a | BHARTIARTL.NS | 2026-11-26 11:48 | developing | severity low | HDFC Bank vaults 30% from Oct low; surpasses Airtel in market cap ranking |
| 7303d452a4a63f48 | HDFCBANK.NS | 2026-11-26 11:48 | developing | severity low | HDFC Bank vaults 30% from Oct low; surpasses Airtel in market cap ranking |
| e7d6ff1180659ff0 | HDFCBANK.NS | 2026-11-26 12:21 | developing | severity low | HDFC Bank Share Price Live Updates: HDFC Bank Stock Price History |
| 5396b4b47bfa50b3 | ICICIBANK.NS | 2026-11-26 16:54 | confirmed | severity low | ICICI Bank Limited |
| 57416f8541e913ef | ITC.NS | 2026-11-26 18:48 | confirmed | severity low | ITC Hotels Limited |
| 38f762756b9292c8 | INFY.NS | 2026-11-26 22:17 | confirmed | severity low | Infosys Limited |
| 2be625d30745d0d6 | HDFCBANK.NS | 2026-11-27 07:09 | developing | severity low | Stock Market Live Updates \| Opening Bell: Sensex falls over 300 pts, Nifty below 25,850; HDFC Bank, BEL slip up to 1% |
| 037193c573a4b925 | INFY.NS | 2026-11-27 09:11 | developing | severity low | Positive breakout: These 4 stocks close above their 200 DMAs |
| 3b915b3d3cc79801 | ICICIBANK.NS | 2026-11-27 10:03 | developing | severity low | ICICI Bank Share Price Live Updates: ICICI Bank Dividend Updates |
| e027b8799e565492 | ICICIBANK.NS | 2026-11-27 10:40 | confirmed | severity low | ICICI Bank Limited |
| 013838cb74c1f078 | INFY.NS | 2026-11-27 10:56 | unconfirmed | unconfirmed | Why IT stocks are down today? TCS, Infosys, Wipro lead losses as Sensex, Nifty fall \| Time to buy for returns ahead? |
| 0f3ba8fde60fdaf8 | TCS.NS | 2026-11-27 10:56 | unconfirmed | unconfirmed | Why IT stocks are down today? TCS, Infosys, Wipro lead losses as Sensex, Nifty fall \| Time to buy for returns ahead? |
| 321e9ed93460d45d | ICICIBANK.NS | 2026-11-27 12:00 | unconfirmed | unconfirmed | Banking stocks hit the accelerator! Nifty Bank index up 18% in 1 month; HDFC Bank, SBI, ICICI Bank- 9 best stocks to buy |
| a3ad1f762b58bcbd | HDFCBANK.NS | 2026-11-27 12:00 | unconfirmed | unconfirmed | Banking stocks hit the accelerator! Nifty Bank index up 18% in 1 month; HDFC Bank, SBI, ICICI Bank- 9 best stocks to buy |

## Review

False alerts: 7 of 11.
Missed alerts: 0.

- Window cut short (D89): the computer shut down at 16:10 on 27 Nov, so the last cycle ran at 15:52 and about 16 hours of the three days were not watched. The owner accepted the 2 days 8 hours that ran (1 Dec 2026).
- Volume: 11 alerts, within the limits throughout (busiest 24 hours 7 of 10; most on one ticker 3 of 3, HDFC Bank on 26-27 Nov, two of them the same court story).
- Right alerts (4): Reliance's old merger tax case closed by the Supreme Court; L&T's battery storage order in Gujarat; the Supreme Court's prosecution-sanction order on HDFC Bank and ICICI Bank (one alert each). Two of these carry the wrong category: the Reliance tax case is filed as corporate action (it is legal), the L&T order as regulatory or legal (it is an order win).
- False alerts (7 of 11) fall into four kinds: a link from a passing mention in the description (SBI), broker views and lists filed as macro shocks (Infosys, HDFC Bank), a reworded story repeated the next day (HDFC Bank, ICICI Bank), and NSE filings whose headline is only the company name (Reliance, subject unknown; Bharti Airtel, an immaterial penalty). None is a wrong figure; each is a story that did not need the owner's attention.
- Missed alerts: none found. Checked the 51 stories stored but not alerted (mostly price pages, market wraps, broker lists and name-only filings rated low) and searched the week's news on the ten tickers on 1 Dec. The search found little dated 26-27 Nov, so a miss there cannot be ruled out.
- Wrong link, not alerted: an ITC Hotels filing (57416f8541e913ef) was linked to ITC.NS because "itc" starts the other company's name.
- Fixed before Gate 4 closed (D90, owner, 2 Dec): replayed under the new rules in the order they were sent, the 4 right alerts still alert and 5 of the 7 false ones do not: SBI (named only in the description), Infosys and HDFC Bank's JPMorgan list (a broker view or list), the HDFC Bank repeat (a repeat of be9816e55bf81ea4) and the ICICI Bank repeat (named only in the description: the reworded headline names HDFC Bank only). L&T headlines that say only "L&T" now link. Still open, for the owner: the two NSE filings whose headline is only the company name still alert, and the ITC Hotels filing still links to ITC.
