#!/usr/bin/env node
import { App, CliCredentialsStackSynthesizer } from "aws-cdk-lib";
import { FleetUserStack } from "../lib/fleet-user-stack";

const app = new App();
const account = process.env.CDK_DEFAULT_ACCOUNT;

// defaults match cloud/aws/fleet.py; override with e.g. `cdk deploy -c regions=us-east-1`
const list = (key: string, dflt: string[]) => {
  const v = app.node.tryGetContext(key);
  return v ? String(v).split(",") : dflt;
};

new FleetUserStack(app, "PokerbotFleetUser", {
  // deploys with your own CLI credentials: no `cdk bootstrap` needed (the stack has no assets)
  synthesizer: new CliCredentialsStackSynthesizer(),
  env: { account, region: process.env.CDK_DEFAULT_REGION ?? "us-east-2" },
  userName: app.node.tryGetContext("userName") ?? "pokerbot-fleet",
  regions: list("regions", ["us-east-1", "us-east-2"]),
  bucket: app.node.tryGetContext("bucket") ?? `pokerbot-${account}`,
  instanceTypes: list("instanceTypes", ["g4dn.*", "g5.*", "g6.*", "g6e.*"]),
});
