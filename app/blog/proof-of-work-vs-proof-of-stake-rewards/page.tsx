import Image from "next/image";
import Link from "next/link";

import { BLOCK_REWARDS as post, LOTTERY_ECONOMY } from "@/lib/blog";
import { articleMetadata, BlogArticle } from "../blog-article";
import styles from "../blog.module.css";

export const metadata = articleMetadata(post);

const references = {
  mining: {
    cite: "Bitcoin Project, n.d.",
    entry: <>Bitcoin Project. (n.d.). <i>Mining.</i> Bitcoin developer guide.</>,
    url: "https://developer.bitcoin.org/devguide/mining.html",
  },
  proposal: {
    cite: "Ethereum.org, 2026a",
    entry: <>Ethereum.org. (2026a, February 23). <i>Block proposal.</i></>,
    url: "https://ethereum.org/developers/docs/consensus-mechanisms/pos/block-proposal/",
  },
  rewards: {
    cite: "Ethereum.org, 2026b",
    entry: <>Ethereum.org. (2026b, September 28). <i>Proof-of-stake rewards and penalties.</i></>,
    url: "https://ethereum.org/developers/docs/consensus-mechanisms/pos/rewards-and-penalties/",
  },
  lido: {
    cite: "Lido, 2023",
    entry: <>Lido. (2023, October 13). <i>Post mortem: Lido on Ethereum Launchnodes slashing incident.</i></>,
    url: "https://blog.lido.fi/post-mortem-launchnodes-slashing-incident/",
  },
  paxos: {
    cite: "Manoylov, 2023",
    entry: <>Manoylov, M. K. (2023, September 15). Paxos recovers its $500,000 ‘fat finger’ Bitcoin transaction fee. <i>The Block.</i></>,
    url: "https://www.theblock.co/news/business/2023-09-15-paxos-recovers-its-500000-fat-finger-bitcoin-transaction-fee-251255",
  },
  block: {
    cite: "mempool.space, 2023",
    entry: <>mempool.space. (2023, September 10). <i>Bitcoin block 807,057</i> [Blockchain record].</>,
    url: "https://mempool.space/block/00000000000000000003c71f775c304277b2afce5c70c557f24d5333d524a35e",
  },
  nakamoto: {
    cite: "Nakamoto, 2008",
    entry: <>Nakamoto, S. (2008). <i>Bitcoin: A peer-to-peer electronic cash system.</i></>,
    url: "https://bitcoin.org/bitcoin.pdf",
  },
  repayment: {
    cite: "Rajesh, 2023",
    entry: <>Rajesh. (2023, November 28). Re: Slashing incident involving Launchnodes validators – Oct 11, 2023 [Online forum post]. <i>Lido Governance.</i></>,
    url: "https://research.lido.fi/t/slashing-incident-involving-launchnodes-validators-oct-11-2023/5631/5",
  },
};

function Cite({ source }: { source: keyof typeof references }) {
  return <a href={`#ref-${source}`}>({references[source].cite})</a>;
}

export default function BlockRewardsPage() {
  return (
    <BlogArticle post={post} references={references}>
      <p>On September 15, 2023, a Bitcoin mining pool called F2Pool sent about 19.82 bitcoin back to Paxos. Five days earlier, Paxos had accidentally attached that amount to a transaction as its fee. F2Pool had mined the block. The Bitcoin software had accepted it. At the prices of the day the mistake was worth about half a million dollars, which made it worth somebody’s time at Paxos to ask for it back. What interests me is that anybody at F2Pool thought the answer should be yes <Cite source="paxos" />.</p>
      <p>In <Link href={`${LOTTERY_ECONOMY.path}#proof-of-work-and-proof-of-stake`}>the lottery economy essay</Link>, I asked how much a musician’s place in the charts tells us about what she deserves to earn. Crypto gives us a sharper version of the question. Here we can specify exactly what somebody had to do to collect the money. Judging by the refund, at least one of the winners thought there was a little more to earning it than that.</p>

      <h2>What did the Bitcoin miner prove?</h2>
      <p>A Bitcoin miner takes the header of a proposed block and runs it through a calculation that produces a number called a hash. The miner can change the input and try again. A number below the network’s target qualifies. Anyone can check a winning result cheaply, and nodes also check that the transactions and the payment the miner claims obey the rules. Finding such a result usually takes a great many tries. The block contains the winning header. It has no field for how many Tuesday afternoons or kilowatt-hours went into finding it <Cite source="mining" />.</p>
      <p>Imagine two machines making guesses at the same speed. One happens to get a qualifying number on its first try. The other runs all afternoon and gets nowhere. The lucky result is every bit as valid. What people are buying with the block reward is a reason for miners to make those attempts in the first place. As valid blocks accumulate, replacing their history requires a competing chain with more accumulated work. There’s a service worth paying for here, even though a single winning hash would make a terrible timesheet <Cite source="nakamoto" />.</p>
      <figure className={styles.figure}>
        <Image src={post.image} alt={post.imageAlt} width={1400} height={684} sizes="(max-width: 800px) 90vw, 700px" />
        <figcaption>One mistaken fee accounted for roughly three quarters of the payout for Bitcoin block 807,057. Amounts are rounded to the nearest hundredth of a bitcoin. <Cite source="block" /></figcaption>
      </figure>
      <p>F2Pool’s block paid about 26.26 BTC. Of that, 6.25 was the subsidy in newly issued bitcoin, 19.82 was the Paxos fee, and about 0.19 came from all the other fees combined. Had Paxos offered an ordinary fee, the network would have applied the same difficulty target. What changed the size of the payday was a mistake at the customer’s end. The refund makes sense to me because I can recognise the pool’s claim to payment for its service and still ask what extra service Paxos received for the extra money <Cite source="block" />.</p>
      <p>Even miners make a distinction like this among themselves. A pool can give its members an easier target and count how often each machine meets it. These results, called <em>shares</em>, let the pool estimate who supplied how much computing power. A miner can get paid for a shift in which somebody else found the winning hash. People who know precisely how proof of work works have gone to the trouble of keeping a second set of accounts to decide what everyone should take home <Cite source="mining" />.</p>

      <h2>What did the Ethereum validator put at stake?</h2>
      <p>Ethereum gives people a different job. Validators have ether on deposit as collateral. The network chooses a validator to propose each block, with the odds weighted by effective stake. Others check blocks and sign votes, called attestations, about the chain they see. A validator can earn a reward for a timely, correct vote even if somebody else proposed the block. Someone who simply holds ether in a wallet earns none of these protocol rewards. The network can check which validator signed a message, when the vote was included and how much stake stood behind it <Cite source="proposal" /> <Cite source="rewards" />.</p>
      <p>On October 11, 2023, Launchnodes was trying to get validators it operated through Lido back online after a data-centre connectivity problem. Twenty validators signed conflicting votes. Being offline ordinarily costs a validator missed rewards and can incur penalties. Signing contradictory votes is a separate, provable offence. Ethereum applied the penalty called <em>slashing</em>, which in this case initially cost one ether per validator. The signatures were enough to establish the offence. To learn that people had been trying to restore a service, I had to read their incident report <Cite source="lido" />.</p>
      <p>Who should take the loss? The people whose ether backed those validators and the people who operated the machines were different parties. Launchnodes transferred 25.663 ETH to cover the initial penalties and missed rewards. In November it reported sending the outstanding balance as well. Both decisions seem right to me. I’d want the network to apply the same rule to every pair of conflicting votes. If I’d entrusted my ether to an operator, I’d also want to know what it intended to do about its mistake. I can check both transfers on a ledger. I learn why the second one was owed by asking who had undertaken to look after whose money <Cite source="lido" /> <Cite source="repayment" />.</p>

      <h2>When is following the rule enough?</h2>
      <p>The best case for saying the winner <em>deserved</em> the reward is the promise made before anybody knew who would win. If I invite you to keep a machine available all night on stated terms, and in the morning I discover your electricity was cheaper than I’d imagined, I still owe you the agreed payment. Likewise, a validator who supplies collateral and does the job has given the network something it asked for. I don’t need your family history to settle that bill. I would need to know considerably more about you to claim that you worked harder than everyone I didn’t pay.</p>
      <p>Where I part company with that defence is when we’re writing <em>tomorrow’s</em> terms. Cheap power gives a miner more attempts for the same money. Ether inherited from an aunt counts towards selection on precisely the same terms as ether saved out of a salary. Those are intelligible rules for buying computing power or putting capital at risk. If we want a rule that gives a newcomer a chance, or pays people for time spent caring for somebody, we’ll have to go and measure something else. Neither protocol ever asked who sat up all night with the aunt.</p>
      <p>I’d pay the musician every royalty promised on a hit. Then I’d ask whether we want the next recording grant to go to whoever already has the most streams. The royalties settle a debt to someone whose work people played. The grant buys a chance to hear something we haven’t heard yet. We’re free to give those two cheques to different people. F2Pool managed to honour a valid Bitcoin payment and send the money back five days later. Surely we can keep two thoughts in our heads when we’re paying a band.</p>
    </BlogArticle>
  );
}
