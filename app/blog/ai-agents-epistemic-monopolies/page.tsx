import type { Metadata } from "next";
import Link from "next/link";

import { BLOG, BLOG_AUTHOR, EPISTEMIC_MONOPOLIES as post, formatBlogDate } from "@/lib/blog";
import { AUTHOR, PAPER } from "@/lib/paper/citation";
import { SITE_ORIGIN } from "@/lib/site";
import styles from "../blog.module.css";

const image = { url: post.image, width: 1400, height: 684, alt: post.imageAlt };

export const metadata: Metadata = {
  title: post.title,
  description: post.description,
  authors: [{ name: AUTHOR.name, url: AUTHOR.path }],
  alternates: { canonical: post.path },
  openGraph: {
    type: "article", siteName: "Shadow Futures", title: post.title, description: post.description,
    url: post.path, publishedTime: post.published, section: "AI economics",
    authors: [BLOG_AUTHOR.url], images: [image],
  },
  twitter: { card: "summary_large_image", title: post.title, description: post.description, images: [image] },
};

const references = {
  arthur: {
    cite: "Arthur, 1989",
    entry: <>Arthur, W. B. (1989). Competing technologies, increasing returns, and lock-in by historical events. <i>The Economic Journal, 99</i>(394), 116–131.</>,
    url: "https://doi.org/10.2307/2234208",
  },
  paper: {
    cite: "Erlic, 2025",
    entry: <>Erlic, M. (2025). <i>Shadow futures: Contribution uncertainty and the self-reinforcing market</i> [Preprint, revised November 2026]. SSRN.</>,
    url: PAPER.doiUrl,
  },
  book: {
    cite: "Erlic, 2026",
    entry: <>Erlic, M. (2026). <i>Shadow futures: How markets choose winners—and lose sight of the alternatives</i> (Free reading ed.).</>,
    url: `${SITE_ORIGIN}/book`,
  },
  hadfield: {
    cite: "Hadfield et al., 2025",
    entry: <>Hadfield, J., Zhang, B., Lien, K., Scholz, F., Fox, J., &amp; Ford, D. (2025, June 13). <i>How we built our multi-agent research system.</i> Anthropic.</>,
    url: "https://www.anthropic.com/research/multi-agent-research-system",
  },
  hayek: {
    cite: "Hayek, 1968/2002",
    entry: <>Hayek, F. A. (2002). Competition as a discovery procedure (M. S. Snow, Trans.). <i>The Quarterly Journal of Austrian Economics, 5</i>(3), 9–23. (Original work published 1968)</>,
    url: "https://mises.org/quarterly-journal-austrian-economics/competition-discovery-procedure",
  },
  hebous: {
    cite: "Hebous et al., 2022",
    entry: <>Hebous, S., Prihardini, D., &amp; Vernon, N. (2022). <i>Excess profit taxes: Historical perspective and contemporary relevance</i> (Working Paper No. 22/187). International Monetary Fund.</>,
    url: "https://doi.org/10.5089/9798400221729.001",
  },
  korinek: {
    cite: "Korinek & Suh, 2024",
    entry: <>Korinek, A., &amp; Suh, D. (2024). <i>Scenarios for the transition to AGI</i> (Working Paper No. 32255). National Bureau of Economic Research.</>,
    url: "https://doi.org/10.3386/w32255",
  },
  salganik: {
    cite: "Salganik et al., 2006",
    entry: <>Salganik, M. J., Dodds, P. S., &amp; Watts, D. J. (2006). Experimental study of inequality and unpredictability in an artificial cultural market. <i>Science, 311</i>(5762), 854–856.</>,
    url: "https://doi.org/10.1126/science.1121066",
  },
  sansbury: {
    cite: "Sansbury, 2024",
    entry: <>Sansbury, J. (2024, November 17). <i>How we build 2.0.</i></>,
    url: "https://www.workbyjacob.com/thoughts/how-we-build-2-0",
  },
  strauss: {
    cite: "Strauss et al., 2026",
    entry: <>Strauss, I., Yang, J., &amp; Mazzucato, M. (2026). “Rich-get-richer”? Platform attention and earnings inequality using Patreon earnings data. <i>Industrial and Corporate Change.</i> Advance online publication.</>,
    url: "https://doi.org/10.1093/icc/dtag044",
  },
  taylor: {
    cite: "Taylor, 2003",
    entry: <>Taylor, J. (2003). <i>Corporation income tax brackets and rates, 1909–2002</i> [Data release]. Internal Revenue Service.</>,
    url: "https://www.irs.gov/pub/irs-soi/02corate.pdf",
  },
  thiel: {
    cite: "Thiel & Masters, 2014",
    entry: <>Thiel, P., &amp; Masters, B. (2014). <i>Zero to one: Notes on startups, or how to build the future.</i> Crown Business.</>,
    url: "https://www.penguinrandomhouse.com/books/234730/zero-to-one-by-peter-thiel-with-blake-masters/",
  },
  treasury: {
    cite: "U.S. Department of the Treasury, 1945",
    entry: <>U.S. Department of the Treasury. (1945). <i>Annual report of the Secretary of the Treasury on the state of the finances for the fiscal year ended June 30, 1944.</i> U.S. Government Printing Office.</>,
    url: "https://fraser.stlouisfed.org/title/194/item/5590",
  },
  yang: {
    cite: "Yang, 2026",
    entry: <>Yang, P. (2026, December 6). <i>How I built the most AI-pilled company in the world | Jacob Sansbury</i> [Video]. YouTube.</>,
    url: "https://www.youtube.com/watch?v=LD0UjRTQSEk&t=1138s",
  },
};

function Cite({ source, locator }: { source: keyof typeof references; locator?: string }) {
  return <a href={`#ref-${source}`}>({references[source].cite}{locator && `, ${locator}`})</a>;
}

export default function EpistemicMonopoliesPage() {
  const url = `${SITE_ORIGIN}${post.path}`;
  const article = {
    "@context": "https://schema.org",
    "@type": "BlogPosting",
    "@id": `${url}#article`,
    url,
    mainEntityOfPage: url,
    isPartOf: { "@id": `${SITE_ORIGIN}${BLOG.path}#blog` },
    headline: post.title,
    description: post.description,
    image: `${SITE_ORIGIN}${post.image}`,
    datePublished: post.published,
    author: BLOG_AUTHOR,
    publisher: { "@type": "Organization", name: "Shadow Futures", url: SITE_ORIGIN },
    inLanguage: "en",
    citation: Object.values(references).map(({ url }) => url),
  };

  return (
    <main id="main-content" className={styles.page}>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(article).replace(/</g, "\\u003c") }} />
      <article className={styles.article}>
        <header>
          <Link className={styles.back} href={BLOG.path}>← Shadow Futures Blog</Link>
          <h1>{post.title}</h1>
          <p className={styles.standfirst}>An AI agent can help a stranger build a rival product. Who can get that stranger a first customer?</p>
          <p className={styles.byline}>
            <span>By <Link href={AUTHOR.path} rel="author">{AUTHOR.name}</Link></span>
            <span aria-hidden="true">·</span>
            <time dateTime={post.published}>{formatBlogDate(post.published)}</time>
          </p>
        </header>
        <div className={styles.prose}>
          <p>Suppose MrBeast lost his channel tomorrow and built an audience just as large under an assumed name. I’d take the bet that he knows something about making videos. Now give me the names of three people who would be making a living on YouTube today if he had become an accountant. You could let him win the bet a hundred times and we’d be no closer to answering the second question.</p>
          <p>Those missing names are what interest me about the economics of artificial superintelligence (ASI). Imagine giving every one of those people an inexhaustible production crew. They can all make the video. A viewer still has to see it, and the viewer has one Saturday afternoon. Who gets that afternoon will help decide who can afford to make a second video. I call a firm with substantial power over which potential rivals ever get that far an <strong>epistemic monopoly</strong>. It can shape what the rest of us ever get to find out.</p>

          <h2>What happens when AI agents can hire the crew?</h2>
          <p>My bet for 2027 is that some firms will cross a threshold in the number of AI agents each employee can direct. Counting chat accounts would tell us very little. I’d look for a team taking on more paying work with the same staff because one agent can split a job, assign other agents, check their work and bring the result back to a person. There is already a modest example. Anthropic’s research system sends agents to investigate different parts of a question in parallel. Its designers also report that the system consumes about fifteen times as many tokens as a chat interaction. Someone has to pay for that crew <Cite source="hadfield" />.</p>
          <p>In the more ambitious post-ASI scenario, a firm could multiply its output a thousandfold without posting a thousand vacancies. That is a thought experiment about the link between growth and employment. What happens to wages depends in part on how quickly the capital needed to automate tasks can be built, a variable that changes the outcome even within formal models of the transition <Cite source="korinek" />.</p>
          <p>Picture two firms that supply software to dental practices. Each has agents good enough to build an insurance-claims tool overnight. One firm’s software is already open on ten thousand reception desks. It can turn on a trial before the other founder has arranged a meeting with a dentist. Give that founder another hundred agents. Which one can get the receptionist to pick up the phone?</p>
          <p>Scale buys real improvements. The first firm can learn from billing mistakes at thousands of practices. It can also use the sales proceeds to secure another distribution agreement. Increasing returns let an early lead change the terms on which customers make later choices <Cite source="arthur" />. Several big suppliers might be fighting furiously over the same desks while an independent developer’s window to enter shrinks from months to a weekend. An opportunity can close before the person best placed to use it learns it was there.</p>

          <h2 id="spawn">How long could we tell whether Spawn had the best engine?</h2>
          <p>If I wanted to make a multiplayer game in a browser today, I’d pick Spawn over almost any other engine. Watch its founder, Jacob Sansbury, ask Savi, the agent inside the game, for mountains and a lake. The mountains rise around his character while he’s still standing there. Ten people run the company that built this. In his December interview with Peter Yang, Sansbury said he thought a company could go public with fewer than twenty people and that he expected to keep Spawn’s own team at ten or fifteen <Cite source="yang" locator="18:58–21:13" />.</p>
          <p>Sansbury offers a good reason to care about the engines that might come after his. In an early design note for Spawn, he imagined giving someone four versions of the app they’d asked for. The interesting moment comes when they spot something in one version they’d never have thought to request <Cite source="sansbury" />. I’d like the same chance to be surprised by someone else’s game engine. Suppose Spawn goes public with fifteen employees. Suppose, too, that by then so many creators and players have gathered there that a rival builds a clever prototype and can’t find a group willing to spend Friday night trying it. I can tell you why I’d choose Spawn today. Five years after that IPO, how would I know whether I’d still choose it if the other team had got a few Fridays with the same players?</p>

          <h2>What a creator market can tell us about merit</h2>
          <p>There is an experiment close to the MrBeast thought experiment that we actually can run. In MusicLab, 14,341 people could listen to unfamiliar songs and download the ones they liked. Some saw what earlier listeners had chosen. For those listeners the researchers ran separate worlds, each with its own download history. Stronger social influence made success more unequal within worlds and less predictable across them. The best songs rarely did badly. Quite a few of the others could end up almost anywhere <Cite source="salganik" />.</p>
          <p>Real creators have rent to pay between uploads. In Patreon earnings data from 2018, 2021 and 2024, researchers found distributions resembling a power law, with a small group collecting a large share. The sample captures what people earned through Patreon. It gives us a window into the odds of earning a living from an audience, while sponsorships and other income remain outside its scope <Cite source="strauss" />. We’ve always had room for a handful of rock stars. I’d be reluctant to tell a dental receptionist that her family’s grocery budget now depends on her becoming one.</p>
          <p>The disturbing feature of the music experiment is also its great luxury. Somebody recorded all the songs before the contest began. In an economy, the first round decides who can pay for studio time. The better a network gets at rewarding an apparent winner, the fewer occasions it may leave for anybody to establish how good that winner really is. That is the paradox of meritocracy I have in mind. Admiration for the achievement is quite compatible with uncertainty about what the same audience might have admired.</p>

          <h2>The comparison budget and shadow deadweight loss</h2>
          <p>In <i>Shadow Futures</i> I call an unrealised history that could have unfolded under the same starting conditions and rules a <strong>shadow future</strong>. Perhaps a different song gets the first download and goes on to win. To describe how much room the market keeps open for such turns, I use a <strong>comparison budget</strong>. At each sale, take the chance that somebody other than the current favourite wins. Add those chances over time. A thousand sales with even odds between two suppliers add 500 units to the budget. A thousand sales with a 99.9% favourite add just one <Cite source="book" locator="chap. 2" />.</p>
          <p>A rival could have a chance at every sale and still face a finite lifetime budget. Half a chance, then a quarter, then an eighth, and so on forever add up to one. My paper shows that if the lifetime sum is finite under each candidate explanation, and the model’s assumptions about what the observer sees and how the explanations can differ hold, even an endless sales record cannot consistently recover the effect of productive inputs across those explanations. Two observers can come to agree on who will win the next sale and still disagree about how much product quality mattered <Cite source="paper" locator="Theorem 1" />. The <Link href="/math">formal assumptions</Link> and the <Link href="/playground">comparison-budget simulator</Link> let you inspect that claim.</p>
          <p>Peter Thiel offers a good reason to tolerate monopoly profits. The prospect of keeping a large prize can persuade a founder to spend years solving a problem everybody else has given up on <Cite source="thiel" />. I’d like the founder to get paid. I’d also like to know what the prize buys on Monday morning. If it buys exclusive access to all the dentists, how many other worthwhile bets have we just taken off the table?</p>
          <p>Hayek’s case for competition turns on discovering facts that nobody possesses before the contest <Cite source="hayek" />. In that spirit, I want a market to be more <i>ergodic</i> in a limited sense. Over time, more genuinely different approaches should have a chance to mature. If running three independent trials takes a year, and one reveals a much cheaper way to process claims, the slower contest can leave everyone wealthier. It can also turn up three expensive duds. The case for keeping a trial open depends on what we stand to learn and what it costs.</p>
          <p>I use <strong>shadow deadweight loss</strong> for the potential welfare forgone when a promising alternative never becomes viable enough to test. Customers save hours using the first claims tool. Those hours can appear in a productivity study. The hours they might have saved with another tool have no row in the spreadsheet. Even a very large measured gain leaves that second quantity open. Counting abandoned projects alone couldn’t put a dollar figure on it.</p>

          <h2>What does an epistemic monopoly earn?</h2>
          <p>A company can give its software away, delight its customers and face two formidable competitors. Ask which companies can authorise a trial on those reception desks and you may get a very short list. That power reaches back a step earlier than the familiar fight over the price of an existing product. It changes the probability that a rival product will exist for anyone to price.</p>
          <p>Alongside wages for labour, interest on capital and profit for bearing entrepreneurial risk, I’d distinguish a fourth source of return. <strong>Epistemic rent</strong> is the part an actor can earn because its position gives it control over which competing experiments can get off the ground. Several kinds of return can arrive in the same bank transfer. The supplier that prevents an outside trial might also employ the engineer who solved the hardest problem in claims processing. Her work deserves better than an argument that writes the whole payment off as rent.</p>
          <p>Here the taxation problem differs from the learning problem. In a separate construction in my paper, an unobserved starting advantage can exactly offset a different effect of quality. Two economies then generate the same probability distribution over every observable market record, yet assign different shares of a payout to productive contribution. A tax office applying the same rule to the same records must give the same answer in both economies. When the correct rent bills differ, that rule has to be wrong in at least one of them. An independent trial or evidence about the starting advantage could change what the tax office knows <Cite source="paper" locator="Theorem 2" />.</p>

          <h2>What would a 90% excess profits tax accomplish?</h2>
          <p>I expect a constituency for marginal excess profits tax rates approaching 90–100% if control over entry becomes a dominant source of wealth. My proposal would let a firm recover its investment and losses and keep a generous allowance for innovation and risk. Only earnings above that benchmark would enter the top bracket. That line is a public choice. An accountant drawing it cannot certify that every dollar above it was unearned.</p>
          <p>Rates on this scale have a history. During World War II the United States raised its statutory excess profits rate to 95%. A postwar credit of 10% of the tax reduced that figure to 85.5%, and a separate limit capped combined taxes relative to the statutory income base <Cite source="treasury" />. From 1952 through 1963, 52% was the top regular federal corporate income tax rate, applying to taxable income above $25,000 <Cite source="taylor" locator="Table 1" />. These were different taxes on different bases. The wartime number gives a sense of what legislators have contemplated. It supplies little guidance about the right rate for a software company.</p>
          <p>Here’s the arithmetic behind my forecast. Suppose a dollar of retained positional rent buys enough control over distribution to generate ten dollars of gross positional rent next cycle. Tax that new rent at 90% and the firm keeps one dollar to repeat the operation. At 95% it keeps fifty cents. In this example the multiplier on retained rent is ten times the fraction left after tax. The stronger the feedback, the closer the break-even rate comes to 100%. Ten is a number I chose so you can do the calculation in your head. Estimating a multiplier for an actual market would require evidence about what firms do with the marginal dollar.</p>
          <p>In the ideal case of a perfectly observable, fixed pure rent, even a 100% tax can leave the marginal productive investment worthwhile. A practical excess profits tax reaches an approximation, and the treatment of losses can decide whether the next risky project gets financed <Cite source="hebous" />. My case for a high marginal rate rests on how much independent entry the policy could restore, weighed against the valuable experiments it might deter. The comparison-budget theorem cannot pick that rate for us.</p>

          <h2>A social dividend and a first customer</h2>
          <p>What would I buy with the receipts? In the dental example, I’d pay a group of willing practices to try an independent supplier for a billing cycle, cover the cost of switching, and let the practices keep their own results and take their data elsewhere. The challenger gets a customer who can say what went wrong. Another developer can use that evidence. The incumbent has every reason to improve its offer. That is one way to replenish a comparison budget without dismantling a useful network.</p>
          <p>I’d also pay a social dividend. A share of the proceeds paid directly to households gives a parent the option to turn down the demand to become a minor celebrity for the sake of next month’s groceries. Some people might use the breathing room to start a business. Somebody else might finish a shift, go home and feed the children. Both have a claim to participate in the wealth the economy produces.</p>
          <p>“Communism 2.0” is my name for the political reckoning I expect if capitalism cannot offer a credible answer to who deserves what. People can live with losing a contest they had a reasonable chance to enter. It is harder to ask them to accept the result as fair when the winner had the power to keep them out and the evidence that might have vindicated them will never exist. My fear is that a dispute we could settle through institutions becomes a struggle for political control, with the old human danger of organised violence behind it.</p>
          <p>Redistribution on those terms could preserve the part of capitalism I most want to keep. Somewhere there is a receptionist who knows exactly why the claims software is wasting her Friday afternoon. She should be able to build a better version, find a practice willing to try it and learn whether she was right. I’d like an economy in which we get to hear back from her.</p>

          <h2 id="references">References</h2>
          <ul className={styles.references}>
            {Object.entries(references).map(([id, ref]) => (
              <li key={id} id={`ref-${id}`}>{ref.entry} <a href={ref.url}>{ref.url}</a></li>
            ))}
          </ul>
        </div>
        <footer><Link href={BLOG.path}>← All blog posts</Link></footer>
      </article>
    </main>
  );
}
