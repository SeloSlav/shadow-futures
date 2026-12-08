import Image from "next/image";
import Link from "next/link";

import { BLOCK_REWARDS, EPISTEMIC_MONOPOLIES, LOTTERY_ECONOMY as post } from "@/lib/blog";
import { articleMetadata, BlogArticle } from "../blog-article";
import styles from "../blog.module.css";

export const metadata = articleMetadata(post);

const references = {
  bolton: {
    cite: "Bolton et al., 2005",
    entry: <>Bolton, G. E., Brandts, J., &amp; Ockenfels, A. (2005). Fair procedures: Evidence from games involving lotteries. <i>The Economic Journal, 115</i>(506), 1054–1076.</>,
    url: "https://doi.org/10.1111/j.1468-0297.2005.01032.x",
  },
  brooker: {
    cite: "Brooker et al., 2011",
    entry: <>Brooker, C. (Writer), Huq, K. (Writer), &amp; Lyn, E. (Director). (2011, December 11). Fifteen million merits (Season 1, Episode 2) [TV series episode]. In <i>Black Mirror</i>. Zeppotron.</>,
    url: "https://www.comedy.co.uk/tv/black_mirror/episodes/1/2/",
  },
  fanti: {
    cite: "Fanti et al., 2019",
    entry: <>Fanti, G., Kogan, L., Oh, S., Ruan, K., Viswanath, P., &amp; Wang, G. (2019). Compounding of wealth in proof-of-stake cryptocurrencies. In I. Goldberg &amp; T. Moore (Eds.), <i>Financial cryptography and data security</i> (pp. 42–61). Springer.</>,
    url: "https://doi.org/10.1007/978-3-030-32101-7_3",
  },
  hartman: {
    cite: "Hartman et al., 2021",
    entry: <>Hartman, A. C., Blair, R. A., &amp; Blattman, C. (2021). Engineering informal institutions: Long-run impacts of alternative dispute resolution on violence and property rights in Liberia. <i>The Journal of Politics, 83</i>(1), 381–389.</>,
    url: "https://doi.org/10.1086/709431",
  },
  merge: {
    cite: "Kapengut & Mizrach, 2023",
    entry: <>Kapengut, E., &amp; Mizrach, B. (2023). An event study of the Ethereum transition to proof-of-stake. <i>Commodities, 2</i>(2), 96–110.</>,
    url: "https://doi.org/10.3390/commodities2020006",
  },
  musiclab: {
    cite: "Salganik et al., 2006",
    entry: <>Salganik, M. J., Dodds, P. S., &amp; Watts, D. J. (2006). Experimental study of inequality and unpredictability in an artificial cultural market. <i>Science, 311</i>(5762), 854–856.</>,
    url: "https://doi.org/10.1126/science.1121066",
  },
  inversion: {
    cite: "Salganik & Watts, 2008",
    entry: <>Salganik, M. J., &amp; Watts, D. J. (2008). Leading the herd astray: An experimental study of self-fulfilling prophecies in an artificial cultural market. <i>Social Psychology Quarterly, 71</i>(4), 338–355.</>,
    url: "https://doi.org/10.1177/019027250807100404",
  },
  strauss: {
    cite: "Strauss et al., 2026",
    entry: <>Strauss, I., Yang, J., &amp; Mazzucato, M. (2026). “Rich-get-richer”? Platform attention and earnings inequality using Patreon earnings data. <i>Industrial and Corporate Change.</i> Advance online publication.</>,
    url: "https://doi.org/10.1093/icc/dtag044",
  },
  watts: {
    cite: "Watts, 2007",
    entry: <>Watts, D. J. (2007, April 15). Is Justin Timberlake a product of cumulative advantage? <i>The New York Times Magazine.</i></>,
    url: "https://pages.stern.nyu.edu/~wgreene/entertainmentandmedia/JustinTimberlakeIdeaLab.pdf",
  },
};

function Cite({ source }: { source: keyof typeof references }) {
  return <a href={`#ref-${source}`}>({references[source].cite})</a>;
}

export default function LotteryEconomyPage() {
  return (
    <BlogArticle post={post} references={references}>
      <p>A reader’s objection to my last post goes something like this. I play a song for a friend. She likes it enough to put it on at a party. By the end of the summer half the people we know can sing the chorus. Somewhere along the way we’ve given that song wildly preferential treatment. Which of us would I have liked to behave differently?</p>
      <p>I’d have put it on at the party myself. A song everybody knows can do something for a room that forty-eight private favourites can’t. What bothers me is the extra conclusion we’re willing to draw on Monday morning, when one of the bands can afford to go back into the studio and another has to cancel its booking. How much does what happened at the party tell us about which band ought to get another year to work? That was the question behind <Link href={EPISTEMIC_MONOPOLIES.path}>my example about MrBeast and the creators we never got to see</Link>.</p>

      <h2>Did MusicLab give one song a head start?</h2>
      <p>In the original MusicLab study, every song started with zero downloads. Across two experiments, 14,341 people encountered the same 48 unfamiliar recordings. Some chose without seeing download counts. Other listeners were assigned to one of eight separate worlds, where they could see what earlier listeners in their own world had downloaded. A download elsewhere couldn’t help a song up their chart. Once the counts started to diverge, two people who arrived with similar tastes might have quite different reasons to click on the very same recording <Cite source="musiclab" />.</p>
      <p>Take “Lockdown” by 52metro. It came 26th among listeners who couldn’t see other people’s choices. In one social world it finished first. In another it came 40th. If those free downloads had carried royalties, I’d happily have paid the band for every one it earned in the first world. I’d have a harder time looking the musicians in the eye in the other one and explaining what was wrong with their record <Cite source="watts" />.</p>
      <figure className={styles.figure}>
        <Image src={post.image} alt={post.imageAlt} width={1400} height={684} sizes="(max-width: 800px) 90vw, 700px" />
        <figcaption>Two of the eight social worlds, alongside the independent listeners’ ranking. The recording was identical in all three settings. <Cite source="watts" /></figcaption>
      </figure>
      <p>What if somebody <em>deliberately</em> tipped the scales? Salganik and Watts did that experiment too. After an initial audience had chosen its favourites, they reversed the displayed download counts in two worlds and let another carry on with the real numbers. Parker Theory’s “She Said” had earned 128 downloads. Post Break Tragedy’s “Florence” had earned nine. New arrivals in the inverted worlds saw those numbers next to the opposite songs. The boost changed what people listened to and bought some songs a lasting advantage over the course of the experiment. Some of the most appealing songs recovered. Overall, listeners downloaded fewer songs in the altered markets <Cite source="inversion" />.</p>
      <p>That last result gives the reader’s objection its due. Earlier listeners sometimes know something worth knowing. Hiding every sign of popularity would throw away their recommendation along with the advantage it confers. What I want to preserve is the chance to hear a song <em>before</em> its low count becomes a reason to skip it. A station can take requests on the drive home and still give an unknown band a session on Friday. The two programmes answer different questions.</p>

      <h2>When the charts become a payroll</h2>
      <p>Now imagine the call to cancel the studio. The engineer needs paying, the drummer has a shift she can’t give away again, and the next song exists only as a voice memo. MusicLab could run a second world for the first recording because all 48 tracks were already finished. Who is going to run the comparison for the song that four people can no longer afford to make?</p>
      <p>Patreon offers a glimpse of what it means to put a household budget on the other side of a popularity count. Strauss, Yang and Mazzucato studied Patreon earnings in 2018, 2021 and 2024. Across creators associated with several platforms, they found highly concentrated earnings consistent with a power law. Those payments cover one source of income. A musician with few patrons might earn a decent living teaching piano. The data also miss the person who considered a music career and took a salaried job before opening an account <Cite source="strauss" />.</p>
      <p>The distinction matters because I have no objection to buying a lottery ticket. I have quite a strong objection to being <em>paid</em> in lottery tickets. Suppose the music school that employs our pianist replaces her hourly wage with a share of the views on videos of her lessons. On Tuesday she finally gets a shy eight-year-old to play with both hands. The parents are delighted. Her colleagues could tell you exactly what she did well. By Friday she still needs a stranger with a large following to share the clip. As more occupations come to depend on cultivating an audience, more people will recognise the distance between doing a good job and having a good week.</p>
      <p>Even the lottery analogy is generous. A losing ticket this Saturday usually leaves your odds next Saturday intact. A musician who misses a month’s rent may sell the instrument. A musician who gets a hit can hire a publicist for the next release. Both might work harder next year than they did this year. Only one walks in with last year’s audience.</p>

      <h2 id="proof-of-work-and-proof-of-stake">What proof of work and proof of stake actually settle</h2>
      <p>Crypto has run an unusually public experiment in deciding what earns a reward. In September 2022 Ethereum switched from proof of work to proof of stake. The same ledger carried on recording people’s balances. On one side of the change, mining equipment made repeated computational attempts to earn the right to add a block. Someone with twice the computing power could make roughly twice as many attempts. On the other side, validators put ether at risk to help secure the ledger, and the chance to propose a block depended on the amount staked. A perfectly good mining rig lost its use for earning Ethereum block rewards that day. Its owner could work just as hard the following morning <Cite source="merge" />.</p>
      <p>Both rules have a defence. Under proof of work, producing a competing history costs computing power and electricity. Under proof of stake, a validator has assets on the line and can lose some for violating the rules. Both also reward access to capital. A miner can buy equipment with yesterday’s winnings. A staker can add a reward to the balance that determines tomorrow’s chance. Pooling lets smaller participants share rewards, even as a large pool comes to represent a substantial share of the activity. In the month before the switch, the Ethermine pool produced 28.6% of Ethereum blocks. The researchers identified Lido as the largest staking pool around the transition. A pool can represent many owners <Cite source="merge" />.</p>
      <p>There’s a wrinkle here I like. In a simple proof-of-stake model, two people start with one coin each. If the next block pays one coin and the winner stakes it, whoever wins the first draw has a two-in-three chance at the second. Before either draw, each person’s expected share is still half. Fanti and colleagues show how changing the schedule of rewards can change how far actual shares drift from their starting points, even when everyone follows the protocol honestly <Cite source="fanti" />. I could show the eventual winner every line of the code and still have a perfectly sensible conversation with the loser about why we chose that rule.</p>
      <p>That is as far as the analogy takes me. Network consensus settles which block belongs in the shared history. Social consensus about rewards asks whether people on the losing side have good reason to keep honouring the arrangement. A blockchain can verify that the right address got paid. It takes a human judgment to decide whether securing the ledger was worth what we paid for it. The same goes for keeping the charts. We can count every download correctly and still disagree about the size of the prize that ought to follow.</p>

      <p>One Bitcoin mining pool actually gave the money back. I follow that payment, and an Ethereum operator’s decision to reimburse its stakers, in <Link href={BLOCK_REWARDS.path}>{BLOCK_REWARDS.title}</Link></p>

      <h2>What people need to agree on to live together</h2>
      <p>One reason I care about agreement over rewards is plain. I want fewer human beings to hurt one another. We’ll always have reasons to quarrel about pay, property and whose turn it is. A rule I can defend even from the losing end gives me a reason to accept a decision today. A hearing where I can challenge a bad decision gives me something to do tomorrow. If neither is available, obtaining power over the people who decide starts to look like my only hope. That is one route by which an economic disagreement can become a dangerous political one.</p>
      <p>There is experimental evidence for pieces of that argument. In a bargaining game, people were more willing to accept an unequal payoff when an unbiased draw had selected it than when the draw itself favoured one side <Cite source="bolton" />. In rural Liberia, researchers studied a programme that taught communities ways of negotiating and mediating disputes. Three years later, treated communities reported fewer violent land disputes. The politically well connected also felt more secure in their property rights, while the less connected felt less secure. That uncomfortable detail matters. A quieter village can still owe some of its residents a better hearing <Cite source="hartman" />.</p>
      <p>Neither a bargaining game nor a land dispute can tell us what a streaming chart will do to political violence. My narrower claim is that people have more room to settle disagreements peacefully when they share some grounds for accepting a loss. I could defend a draw for one last studio slot between two qualified bands. I couldn’t defend making the losing band’s access to food depend on that draw. A secure income floor and a chance to enter another contest give the losing side something more substantial than a lecture on the fairness of the rules.</p>

      <h2>The job Bing wins in <i>Black Mirror</i></h2>
      <p>In “Fifteen Million Merits,” Bing earns merits pedalling a stationary bike. He hears Abi sing and spends the merits left to him by his brother on a ticket for her to audition on <i>Hot Shot</i>. That first act of preferential treatment is lovely. He heard a voice he wanted other people to hear. What makes the scene turn sour is how much authority the judges have over what Abi can do with it. They steer her towards adult entertainment. The other job waiting for her is back on the bike <Cite source="brooker" />.</p>
      <p>Bing eventually gets onstage himself. He threatens to hurt himself and denounces the whole arrangement. The judges recognise a performance their audience would pay to see. They offer him a regular slot, and he takes it. I find his acceptance more disturbing than his outburst. He can mean every word of his protest, and the programme can sell every word. Tomorrow the people on the bikes will be able to watch a man tell them exactly what’s wrong with riding one.</p>
      <p>I keep coming back to the moment Bing hears Abi sing. I want him to tell somebody. I want the band at the party to have its hit and the pianist to share the clip if the child and her parents are pleased with it. I’d also like her to be paid for Tuesday’s lesson by Friday, even if the only people who ever watch that clip are two proud grandparents. That is a rule about rewards I could explain to everybody in the room.</p>
    </BlogArticle>
  );
}
